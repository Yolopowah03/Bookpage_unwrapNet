"""Trains BookpageUnwrapNet on the teacher's labels.

  python train.py --name first                     # full run
  python train.py --name overfit --subset 8 --no-aug --epochs 60 --smooth 0 --fold 0
  python train.py --name frac25 --train-frac 0.25  # data curve
  python train.py --name lines --w-lines 0.05      # plus the straight-lines loss

Writes runs/<name>/: config.json, log.csv, curves.png, best.pt (lowest
validation EPE, EMA weights) and last.pt. Pick the GPU with
CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=<n>.

EPE (end-point error) is the distance, in px of the photo, between where the
network and the teacher say a point of the flat page is.
"""
import argparse
import csv
import json
import math
import time
from tqdm import tqdm

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import torch  # noqa: E402
import torch.nn.functional as F  # noqa: E402
from torch.optim.swa_utils import AveragedModel, get_ema_multi_avg_fn  # noqa: E402

from common import DEFAULT_DATASET, LABEL_GRID, RUNS_DIR  # noqa: E402
from data import AUG, IMAGENET_MEAN, IMAGENET_STD, DewarpDataset, INPUT_SIZE, Sample, load_split  # noqa: E402
from model import BookpageUnwrapNet  # noqa: E402

CONFIG = dict(
    backbone="resnet18",
    ctrl_grid=[16, 12],
    input_size=list(INPUT_SIZE),
    epochs=80,
    samples_per_epoch=2000,
    batch_size=16,
    lr_head=1e-3,
    lr_backbone=1e-4,
    weight_decay=1e-4,
    warmup_epochs=3,
    ema_decay=0.998,
    w_size=0.1,
    w_smooth=0.01,
    w_fold=1.0,
    w_recon=0.0,          # image reconstruction loss, on in the last recon_epochs
    recon_epochs=30,
    w_lines=0.0,          # straight-lines loss (line_loss); 0.05 recommended, 0 = as before
    lines_start_epoch=10, # from this epoch on, when the maps are already roughly right
    aug=True,
    train_frac=1.0,
    subset=0,             # >0: only the first N training photos (overfit test)
    num_workers=8,
    seed=0,
)


def map_det(m):
    """Jacobian determinant of a (B, 2, H, W) map per grid cell, relative to
    the identity's: 1 = no change of area, <= 0 = folded."""
    gh, gw = m.shape[-2:]
    xu, yu = m[:, 0, :-1, 1:] - m[:, 0, :-1, :-1], m[:, 1, :-1, 1:] - m[:, 1, :-1, :-1]
    xv, yv = m[:, 0, 1:, :-1] - m[:, 0, :-1, :-1], m[:, 1, 1:, :-1] - m[:, 1, :-1, :-1]
    return (xu * yv - xv * yu) / ((2.0 / (gw - 1)) * (2.0 / (gh - 1)))


def reconstruction(image, grid_map, size=(256, 192)):
    """The input flattened by a map, at low resolution (training only)."""
    g = F.interpolate(grid_map, size=size, mode="bilinear", align_corners=True)
    return F.grid_sample(image, g.permute(0, 2, 3, 1), align_corners=True, padding_mode="border")


GRAY = torch.tensor([0.299, 0.587, 0.114]).view(1, 3, 1, 1)


def line_loss(image, grid_map, n_strips=8, win=15):
    """How far the lines of text are from straight in the input flattened by
    the map, needing no label: the same measurement as refine.refine_lines,
    differentiable. The flat page is cut into vertical strips; each strip's
    row profile of ink (dark against the local mean) should match its
    neighbour's, line for line. Loss = 1 - normalized correlation of
    neighbouring profiles, weighted by their ink. The gradient reaches the
    map through grid_sample."""
    mean = torch.tensor(IMAGENET_MEAN, device=image.device).view(1, 3, 1, 1)
    std = torch.tensor(IMAGENET_STD, device=image.device).view(1, 3, 1, 1)
    gray = ((image.float() * std + mean) * GRAY.to(image.device)).sum(1, keepdim=True)
    h, w = image.shape[-2:]
    g = F.interpolate(grid_map.float(), size=(h, w), mode="bilinear", align_corners=True)
    flat = F.grid_sample(gray, g.permute(0, 2, 3, 1), align_corners=True, padding_mode="border")
    local = F.avg_pool2d(flat, win, stride=1, padding=win // 2, count_include_pad=False)
    ink = F.relu(local - flat)[:, 0]                                     # (B, H, W)
    ws = w // n_strips
    prof = ink[:, :, :ws * n_strips].reshape(ink.shape[0], h, n_strips, ws).mean(-1)   # (B, H, S)
    prof = prof - prof.mean(1, keepdim=True)
    a, b = prof[:, :, :-1], prof[:, :, 1:]
    na, nb = a.norm(dim=1), b.norm(dim=1)
    ncc = (a * b).sum(1) / (na * nb + 1e-8)                               # (B, S-1)
    weight = (na * nb).sqrt().detach()
    return ((1 - ncc) * weight).sum() / (weight.sum() + 1e-8)


def compute_losses(out, batch, model, cfg, recon_on, lines_on=False):
    m, lab = out["map"], batch["label"]
    delta = out["ctrl"] - model.ctrl_identity
    d2v = delta[:, :, 2:] - 2 * delta[:, :, 1:-1] + delta[:, :, :-2]
    d2u = delta[:, :, :, 2:] - 2 * delta[:, :, :, 1:-1] + delta[:, :, :, :-2]
    losses = {
        "map": (m - lab).abs().mean(),
        "size": (out["log_size"] - batch["log_size"]).abs().mean(),
        "smooth": d2v.abs().mean() + d2u.abs().mean(),
        "fold": F.relu(0.2 - map_det(m)).mean(),
    }
    total = (losses["map"] + cfg["w_size"] * losses["size"] + cfg["w_smooth"] * losses["smooth"]
             + cfg["w_fold"] * losses["fold"])
    if recon_on:
        losses["recon"] = (reconstruction(batch["image"], m) - reconstruction(batch["image"], lab)).abs().mean()
        total = total + cfg["w_recon"] * losses["recon"]
    if lines_on:
        losses["lines"] = line_loss(batch["image"], m)
        total = total + cfg["w_lines"] * losses["lines"]
    losses["total"] = total
    return losses


@torch.no_grad()
def evaluate(model, loader, device):
    """EPE in px of the photo (mean, p95), size error, folded cells."""
    model.eval()
    errs, size_errs, folds, per_photo = [], [], 0, {}
    for batch in loader:
        img = batch["image"].to(device, non_blocking=True)
        with torch.autocast(device_type="cuda", dtype=torch.float16):
            out = model(img)
        d = (out["map"].cpu() - batch["label"]) * batch["half_box"][:, :, None, None]
        e = torch.hypot(d[:, 0], d[:, 1])
        errs.append(e.flatten())
        size_errs.append((out["log_size"].cpu() - batch["log_size"]).abs().exp().sub(1).flatten())
        folds += int((map_det(out["map"]) <= 0).sum())
        for name, ei in zip(batch["name"], e):
            per_photo[name] = float(ei.mean())
    e = torch.cat(errs)
    return {"epe": float(e.mean()), "epe_p95": float(torch.quantile(e, 0.95)),
            "size_err": float(torch.cat(size_errs).mean()), "folds": folds}, per_photo


def plot(log_rows, path):
    ep = [r["epoch"] for r in log_rows]
    fig, ax = plt.subplots(1, 2, figsize=(11, 4))
    ax[0].plot(ep, [r["train_map"] for r in log_rows], label="train L_map")
    ax[0].set_yscale("log"); ax[0].set_xlabel("epoch"); ax[0].legend()
    ax[1].plot(ep, [r["val_epe"] for r in log_rows], label="val EPE mean")
    ax[1].plot(ep, [r["val_epe_p95"] for r in log_rows], label="val EPE p95")
    ax[1].set_ylabel("px of the photo"); ax[1].set_xlabel("epoch"); ax[1].legend()
    fig.tight_layout(); fig.savefig(path, dpi=110); plt.close(fig)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--name", required=True)
    for k, v in CONFIG.items():
        if isinstance(v, bool):
            continue
        if isinstance(v, list):
            ap.add_argument("--" + k.replace("_", "-"), type=type(v[0]), nargs=len(v), default=v)
        else:
            ap.add_argument("--" + k.replace("_", "-"), type=type(v), default=v)
    ap.add_argument("--no-aug", action="store_true")
    ap.add_argument("--smooth", type=float, default=None, help="shortcut for --w-smooth")
    ap.add_argument("--fold", type=float, default=None, help="shortcut for --w-fold")
    ap.add_argument("--dataset", type=str, default=str(DEFAULT_DATASET), help="path to the dataset")
    args = ap.parse_args()
    cfg = {k: getattr(args, k) for k in CONFIG if k != "aug"}
    cfg["aug"] = not args.no_aug
    if args.smooth is not None:
        cfg["w_smooth"] = args.smooth
    if args.fold is not None:
        cfg["w_fold"] = args.fold
    cfg["dataset"] = args.dataset

    run = RUNS_DIR / args.name
    run.mkdir(parents=True, exist_ok=True)
    torch.manual_seed(cfg["seed"])
    rng = np.random.default_rng(cfg["seed"])
    device = torch.device("cuda")

    train_names = load_split(cfg["dataset"], "train")
    if cfg["train_frac"] < 1.0:
        k = max(1, round(cfg["train_frac"] * len(train_names)))
        train_names = sorted(rng.choice(train_names, k, replace=False).tolist())
    if cfg["subset"]:
        train_names = train_names[:cfg["subset"]]
    val_names = load_split(cfg["dataset"], "val")
    if cfg["subset"]:
        val_names = train_names  # overfit test: does it learn what it has seen?
    cfg["train_names"], cfg["val_names"] = train_names, val_names
    (run / "config.json").write_text(json.dumps(cfg, indent=1))
    print(f"train {len(train_names)} photos, val {len(val_names)}", flush=True)

    size = tuple(cfg["input_size"])
    train_ds = DewarpDataset(cfg["dataset"], train_names, train=True, samples_per_epoch=cfg["samples_per_epoch"],
                             aug=AUG if cfg["aug"] else None, size=size)
    val_ds = DewarpDataset(cfg["dataset"], val_names, train=False, size=size)
    train_dl = torch.utils.data.DataLoader(train_ds, batch_size=cfg["batch_size"], shuffle=False, drop_last=True,
                                           num_workers=cfg["num_workers"], pin_memory=True, persistent_workers=True)
    val_dl = torch.utils.data.DataLoader(val_ds, batch_size=cfg["batch_size"], shuffle=False,
                                         num_workers=min(4, cfg["num_workers"]), pin_memory=True)

    model = BookpageUnwrapNet(cfg["backbone"], tuple(cfg["ctrl_grid"]), LABEL_GRID).to(device)
    # the size head starts at the training mean, not at a size of 1
    mean_size = np.mean([np.log(s.out_size / (s.crop_size - 1)) for s in train_ds.samples], axis=0)
    with torch.no_grad():
        model.size_head[-1].bias.copy_(torch.tensor(mean_size, dtype=torch.float32))

    head_params = list(model.grid_head.parameters()) + list(model.size_head.parameters())
    opt = torch.optim.AdamW([{"params": model.backbone.parameters(), "lr": cfg["lr_backbone"]},
                             {"params": head_params, "lr": cfg["lr_head"]}], weight_decay=cfg["weight_decay"])
    steps_per_epoch = len(train_dl)
    total_steps = cfg["epochs"] * steps_per_epoch
    warm = cfg["warmup_epochs"] * steps_per_epoch

    def lr_factor(step):
        if step < warm:
            return (step + 1) / warm
        return 0.5 * (1 + math.cos(math.pi * (step - warm) / max(1, total_steps - warm)))
    sched = torch.optim.lr_scheduler.LambdaLR(opt, lr_factor)
    scaler = torch.amp.GradScaler()
    ema = AveragedModel(model, multi_avg_fn=get_ema_multi_avg_fn(cfg["ema_decay"]), use_buffers=True)

    log_rows, best = [], float("inf")
    for epoch in tqdm(range(1, cfg["epochs"] + 1)):
        model.train()
        t0 = time.perf_counter()
        recon_on = cfg["w_recon"] > 0 and epoch > cfg["epochs"] - cfg["recon_epochs"]
        lines_on = cfg["w_lines"] > 0 and epoch >= cfg["lines_start_epoch"]
        sums = {}
        for batch in tqdm(train_dl):
            batch = {k: v.to(device, non_blocking=True) if torch.is_tensor(v) else v for k, v in batch.items()}
            with torch.autocast(device_type="cuda", dtype=torch.float16):
                out = model(batch["image"])
            losses = compute_losses(out, batch, model, cfg, recon_on, lines_on)
            opt.zero_grad(set_to_none=True)
            scaler.scale(losses["total"]).backward()
            scaler.unscale_(opt)
            torch.nn.utils.clip_grad_norm_(model.parameters(), 5.0)
            scaler.step(opt)
            scaler.update()
            sched.step()
            ema.update_parameters(model)
            for k, v in losses.items():
                sums[k] = sums.get(k, 0.0) + float(v)

        metrics, per_photo = evaluate(ema.module, val_dl, device)
        row = {"epoch": epoch, **{f"train_{k}": v / steps_per_epoch for k, v in sums.items()},
               **{f"val_{k}": v for k, v in metrics.items()}, "lr_head": opt.param_groups[1]["lr"],
               "time_s": round(time.perf_counter() - t0, 1)}
        log_rows.append(row)
        with open(run / "log.csv", "w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=list(dict.fromkeys(k for r in log_rows for k in r)))
            w.writeheader(); w.writerows(log_rows)
        plot(log_rows, run / "curves.png")

        ckpt = {"config": cfg, "model": ema.module.state_dict(), "epoch": epoch, "metrics": metrics,
                "per_photo": per_photo}
        torch.save(ckpt, run / "last.pt")
        if metrics["epe"] < best:
            best = metrics["epe"]
            torch.save(ckpt, run / "best.pt")
        print(f"epoch {epoch:3d}  L_map {row['train_map']:.5f}  val EPE {metrics['epe']:.1f} px "
              f"(p95 {metrics['epe_p95']:.1f})  size {100 * metrics['size_err']:.1f}%  folds {metrics['folds']}  "
              f"{row['time_s']} s", flush=True)
    print(f"best val EPE {best:.2f} px -> {run / 'best.pt'}")


if __name__ == "__main__":
    main()
