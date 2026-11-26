"""Measures a trained BookpageUnwrapNet against the teacher on a split of the dataset.

  python evaluate.py runs/first/best.pt                 # validation split
  python evaluate.py runs/first/best.pt --split train   # how well it fits what it saw
  python evaluate.py runs/first/best.pt --split test    # photos no training run looked at
  python evaluate.py runs/first/best.pt --no-refine     # the network alone

Every photo goes through the same pipeline as infer.py, on the full-resolution
YOLO crop the teacher saw. Per photo, in px of the photo unless said:
  epe_net      mean distance between where the network and the teacher put
               each point of the flat page (also p95), in the teacher's frame
  epe_refined  the same after refine.refine_lines
  epe_none     the same for "do nothing" (the crop as it is): the network has
               to be well below it to be doing any flattening
  lines_net, lines_refined, lines_teacher
               how far the lines of the flat page are from straight, in line
               heights (refine.line_residual; 0 = straight): needs no teacher,
               so it also judges the teacher
  size_err     error of the network's output size, against the teacher's
  folds        cells of the refined map folded over (mirrored text)
plus the time of every step of the pipeline.

Writes to runs/<name>/eval_<split>/: per_photo.csv, summary.json and, unless
--no-sheets, sheets/<name>.jpg: the crop with the teacher's map (green), the
network's (red), the refined one (blue) and the output frame (white); the
teacher's page; the network's page; the final page (refined, whole sheet).
"""
import os
os.environ.setdefault("OPENBLAS_NUM_THREADS", "4")   # before numpy: see infer.py

import argparse
import json
from pathlib import Path

import cv2
import numpy as np
import pandas as pd
import torch

import bspline
import refine
from common import DEFAULT_DATASET, LABEL_GRID, from_norm, load_teacher, restore_cv_threads
from data import load_split
from infer import dewarp, draw_grid
from model import load_model

SHEET_HEIGHT = 1000


def photo_crop(dataset_dir, name):
    """The photo's YOLO crop as the teacher saw it (same box, no new YOLO run),
    the teacher's label in px of that crop and the teacher's output size."""
    meta = json.loads((Path(dataset_dir) / "meta" / f"{name}.json").read_text())
    lab = np.load(Path(dataset_dir) / "labels" / f"{name}.npz")
    x0, y0, x1, y1 = (int(v) for v in lab["yolo_box"])
    img = cv2.cvtColor(cv2.imread(meta["source"], cv2.IMREAD_COLOR), cv2.COLOR_BGR2RGB)
    label = lab["label_px"].astype(np.float64) - np.array([x0, y0], np.float64)[:, None, None]
    return img[y0:y1, x0:x1], label, lab["out_size"].astype(np.float64)


def map_px(ctrl, crop_shape):
    """The map of a set of controls on the label grid, in px of the crop."""
    m = bspline.evaluate(ctrl, LABEL_GRID)
    h, w = crop_shape[:2]
    return np.stack([from_norm(m[0], 0, w), from_norm(m[1], 0, h)])


def epe(pred_px, label_px):
    e = np.hypot(*(pred_px - label_px)).ravel()
    return float(e.mean()), float(np.percentile(e, 95))


def folds(m):
    """Cells of a (2, rows, cols) map whose Jacobian is <= 0 (folded over)."""
    xu, yu = m[0, :-1, 1:] - m[0, :-1, :-1], m[1, :-1, 1:] - m[1, :-1, :-1]
    xv, yv = m[0, 1:, :-1] - m[0, :-1, :-1], m[1, 1:, :-1] - m[1, :-1, :-1]
    return int(((xu * yv - xv * yu) <= 0).sum())


def draw_points(img, label_crop, color, every=4, thickness=None):
    """The teacher's label (2, rows, cols), in px of the crop, over img."""
    h, w = img.shape[:2]
    thickness = thickness or max(1, round(max(h, w) / 800))
    gx, gy = label_crop
    for i in list(range(0, gx.shape[0], every)) + [gx.shape[0] - 1]:
        cv2.polylines(img, [np.round(np.stack([gx[i], gy[i]], 1) * 4).astype(np.int32)], False,
                      color, thickness, cv2.LINE_AA, shift=2)
    for j in list(range(0, gx.shape[1], every)) + [gx.shape[1] - 1]:
        cv2.polylines(img, [np.round(np.stack([gx[:, j], gy[:, j]], 1) * 4).astype(np.int32)], False,
                      color, thickness, cv2.LINE_AA, shift=2)
    return img


def sheet(panels, title):
    def fit_h(a):
        return cv2.resize(a, (max(1, round(a.shape[1] * SHEET_HEIGHT / a.shape[0])), SHEET_HEIGHT),
                          interpolation=cv2.INTER_AREA)
    gap = np.full((SHEET_HEIGHT, 10, 3), 255, np.uint8)
    row = [fit_h(panels[0])]
    for p in panels[1:]:
        row += [gap, fit_h(p)]
    s = np.hstack(row)
    bar = np.full((40, s.shape[1], 3), 255, np.uint8)
    cv2.putText(bar, title, (10, 28), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 0, 0), 2, cv2.LINE_AA)
    return np.vstack([bar, s])


def fmt(v, spec):
    return "-" if v is None or (isinstance(v, float) and np.isnan(v)) else format(v, spec)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("ckpt")
    ap.add_argument("--dataset", default=None, help="default: the one the model was trained on")
    ap.add_argument("--split", default="val", choices=["val", "train", "test"])
    ap.add_argument("--out", default=None)
    ap.add_argument("--no-sheets", action="store_true")
    ap.add_argument("--no-refine", action="store_true", help="evaluate the network's map as it is")
    ap.add_argument("--margins", action="store_true", help="refine also the left and right text edges")
    ap.add_argument("--extent", default="page", choices=["page", "net"], help="output frame of the final page")
    args = ap.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    net, cfg = load_model(args.ckpt, device)
    teacher, _ = load_teacher()
    restore_cv_threads()
    dataset_dir = args.dataset or cfg.get("dataset", str(DEFAULT_DATASET))
    out_dir = Path(args.out) if args.out else Path(args.ckpt).parent / f"eval_{args.split}"
    (out_dir / "sheets").mkdir(parents=True, exist_ok=True)
    opts = dict(teacher=teacher, refine_lines=not args.no_refine, extent=args.extent, margins=args.margins)

    names = load_split(dataset_dir, args.split)
    ident = bspline.identity_controls(net.ctrl_grid)
    dewarp(net, np.full((640, 480, 3), 255, np.uint8), device, **opts)   # warm-up, not timed

    rows, times = [], {}
    for name in names:
        crop, label, teacher_size = photo_crop(dataset_dir, name)
        teacher_img = cv2.cvtColor(cv2.imread(str(Path(dataset_dir) / "teacher" / f"{name}.jpg")), cv2.COLOR_BGR2RGB)
        raw, _, _ = dewarp(net, crop, device, refine_lines=False, extent="net")
        out, ctrl, info = dewarp(net, crop, device, times, **opts)

        m_net, m_ref = map_px(info["ctrl_net"], crop.shape), map_px(ctrl, crop.shape)
        e_net, e_ref, e_none = epe(m_net, label), epe(m_ref, label), epe(map_px(ident, crop.shape), label)
        size = np.array(info["out_size_net"], np.float64)
        r = info["refine"] or {}
        rows.append({
            "name": name, "epe_net": e_net[0], "epe_net_p95": e_net[1], "epe_refined": e_ref[0],
            "epe_refined_p95": e_ref[1], "epe_none": e_none[0],
            "lines_net": refine.line_residual(raw), "lines_refined": refine.line_residual(out),
            "lines_teacher": refine.line_residual(teacher_img),
            "size_err_w": abs(size[0] / teacher_size[0] - 1), "size_err_h": abs(size[1] / teacher_size[1] - 1),
            "folds": folds(m_ref), "refined": bool(r.get("applied")), "frame": [round(v, 2) for v in info["domain"]],
        })
        rows[-1] = {k: (np.nan if v is None else v) for k, v in rows[-1].items()}

        if not args.no_sheets:
            grids = draw_points(draw_grid(crop, info["ctrl_net"], color=(255, 0, 0)), label, color=(0, 200, 0))
            if r.get("applied"):
                draw_grid(crop, ctrl, color=(0, 90, 255), img=grids)
            draw_grid(crop, ctrl, color=(0, 90, 255), every=10**6, domain=info["domain"], frame=(255, 255, 255),
                      img=grids)
            x = rows[-1]
            title = (f"{name}  EPE net {x['epe_net']:.0f} / refined {x['epe_refined']:.0f} px   lines net "
                     f"{fmt(x['lines_net'], '.2f')} / refined {fmt(x['lines_refined'], '.2f')} / teacher "
                     f"{fmt(x['lines_teacher'], '.2f')}   |  teacher  |  network  |  final")
            cv2.imwrite(str(out_dir / "sheets" / f"{name}.jpg"),
                        cv2.cvtColor(sheet([grids, teacher_img, raw, out], title), cv2.COLOR_RGB2BGR),
                        [cv2.IMWRITE_JPEG_QUALITY, 85])
        print(f"{name}: EPE {rows[-1]['epe_net']:.1f} -> {rows[-1]['epe_refined']:.1f} px, lines "
              f"{fmt(rows[-1]['lines_net'], '.3f')} -> {fmt(rows[-1]['lines_refined'], '.3f')} "
              f"(teacher {fmt(rows[-1]['lines_teacher'], '.3f')})", flush=True)

    df = pd.DataFrame(rows).sort_values("epe_refined", ascending=False)
    df.to_csv(out_dir / "per_photo.csv", index=False)
    mean = lambda c: float(df[c].mean())   # pandas skips the photos without regular text
    summary = {"split": args.split, "photos": len(df), "refine": not args.no_refine, "margins": args.margins,
               "extent": args.extent,
               **{c: mean(c) for c in ("epe_net", "epe_net_p95", "epe_refined", "epe_refined_p95", "epe_none",
                                       "lines_net", "lines_refined", "lines_teacher")},
               "size_err": float(df[["size_err_w", "size_err_h"]].values.mean()), "folds": int(df["folds"].sum()),
               **{f"ms_{k}": 1000 * float(np.mean(v)) for k, v in times.items()}}
    (out_dir / "summary.json").write_text(json.dumps(summary, indent=1))

    pd.set_option("display.width", 220)
    print()
    print(df.drop(columns=["frame"]).to_string(index=False, float_format=lambda v: f"{v:.3f}" if abs(v) < 2 else f"{v:.1f}"))
    print(f"\n{args.split}: {len(df)} photos   EPE vs teacher: network {summary['epe_net']:.1f} px -> refined "
          f"{summary['epe_refined']:.1f} px (do nothing {summary['epe_none']:.1f})")
    print(f"lines off straight (line heights): network {summary['lines_net']:.3f} -> refined "
          f"{summary['lines_refined']:.3f}   teacher {summary['lines_teacher']:.3f}")
    print(f"size {100 * summary['size_err']:.1f}%  folds {summary['folds']}")
    if times:
        print("time per photo: " + ", ".join(f"{k} {1000 * np.mean(v):.0f} ms" for k, v in times.items())
              + f"; total {1000 * sum(np.mean(v) for v in times.values()):.0f} ms")
    print(f"-> {out_dir}")


if __name__ == "__main__":
    main()
