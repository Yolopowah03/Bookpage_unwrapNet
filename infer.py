"""Flattens photos with a trained BookpageUnwrapNet.

  python infer.py runs/first/best.pt ../llibres/20260115_171430.jpg --out out_infer
  python infer.py runs/first/best.pt ../llibres --out out_infer --overlay

  photo --YOLO bbox--> page crop --resize--> network --> 16x12 controls + output size
        --YOLO seg--> sheet mask
        --refine.refine_lines--> controls whose rows follow the lines of text
        --refine.page_extent--> output frame = the whole sheet
        --B-spline--> map at full output resolution --cv2.remap--> flat page

--no-refine and --extent net give back the network alone (the teacher's frame).
Writes <name>.jpg (and <name>_grid.jpg with --overlay: the crop with the
network's map in red, the refined one in blue and the output frame in white),
and prints the time of every step.
"""
import os
# OpenBLAS would start one thread per core and the small matrix products of
# the B-spline and the refinement would fight over them; must precede numpy
os.environ.setdefault("OPENBLAS_NUM_THREADS", "4")

import argparse
import time
from pathlib import Path

import cv2
import numpy as np
import torch

import bspline
import refine
from common import IMAGE_EXTENSIONS, from_norm, load_teacher, restore_cv_threads
from data import INPUT_SIZE, corner_quad, make_input, to_tensor
from model import load_model


def predict(net, crop, device, size=INPUT_SIZE):
    """Network on an RGB crop: controls (2, Kh, Kw) in [-1, 1] of the crop
    and the output size (w, h) in px."""
    h, w = crop.shape[:2]
    x, _ = make_input(crop, corner_quad(0, 0, w - 1, h - 1), size)
    with torch.no_grad(), torch.autocast(device_type=device.type, dtype=torch.float16,
                                         enabled=device.type == "cuda"):
        ctrl, log_size = net.controls(to_tensor(x)[None].to(device))
    ctrl = ctrl[0].float().cpu().numpy().astype(np.float64)
    ls = log_size[0].float().cpu().numpy()
    out_w = max(2, int(round(np.exp(ls[0]) * (w - 1))))
    out_h = max(2, int(round(np.exp(ls[1]) * (h - 1))))
    return ctrl, (out_w, out_h)


FULL = (0.0, 1.0, 0.0, 1.0)   # the network's own frame, (u0, u1, v0, v1)


def dense_map(ctrl, out_size, crop_shape, domain=FULL):
    """B-spline at every output pixel, in px of the crop: map_x, map_y for
    cv2.remap. `domain` (u0, u1, v0, v1) is the part of the parameter plane
    the output covers; past [0, 1] the map is continued linearly."""
    out_w, out_h = out_size
    u0, u1, v0, v1 = domain
    if domain == FULL:
        bv = bspline.basis(ctrl.shape[1], out_h).astype(np.float32)
        bu_t = bspline.basis(ctrl.shape[2], out_w).T.astype(np.float32).copy()
    else:
        bv = bspline.basis_ext(ctrl.shape[1], np.linspace(v0, v1, out_h)).astype(np.float32)
        bu_t = bspline.basis_ext(ctrl.shape[2], np.linspace(u0, u1, out_w)).T.astype(np.float32).copy()
    c = ctrl.astype(np.float32)
    h, w = crop_shape[:2]
    # [-1, 1] -> px (common.from_norm) folded into the small matrix, all in float32;
    # (out_h x Kh) @ (Kh x Kw) first, then x (Kw x out_w): the cheap order
    map_x = (bv @ ((c[0] + 1) * (0.5 * (w - 1)))) @ bu_t
    map_y = (bv @ ((c[1] + 1) * (0.5 * (h - 1)))) @ bu_t
    return map_x, map_y


def dewarp(net, crop, device, times=None, teacher=None, refine_lines=True, extent="page", margins=False):
    """RGB crop -> flat RGB page, the final controls, and what happened:
    {"ctrl_net": the network's controls, "domain": the output frame,
    "out_size_net": the network's output size for its own frame,
    "refine": refine_lines' report, "page": whether a sheet was found}.
    `times` collects seconds per step. The sheet mask (refinement and frame)
    needs `teacher` (common.load_teacher) for its YOLO segmentation."""
    def tick(name, t0):
        if times is not None:
            times.setdefault(name, []).append(time.perf_counter() - t0)
        return time.perf_counter()

    t = time.perf_counter()
    ctrl, out_size = predict(net, crop, device)
    if device.type == "cuda":
        torch.cuda.synchronize()
    t = tick("network", t)
    info = {"ctrl_net": ctrl, "out_size_net": out_size, "domain": FULL, "refine": None, "page": False}

    page = None
    if teacher is not None and (refine_lines or extent == "page"):
        page = refine.page_mask(crop, teacher)
        info["page"] = page is not None
        t = tick("seg", t)
    if refine_lines:
        ctrl, info["refine"] = refine.refine_lines(crop, ctrl, out_size, page, margins=margins)
        t = tick("refine", t)
    if extent == "page" and page is not None:
        keep = (info["refine"] or {}).get("text_box")
        info["domain"] = refine.page_extent(ctrl, page, crop.shape, keep=keep)
        u0, u1, v0, v1 = info["domain"]
        out_size = (max(2, int(round(out_size[0] * (u1 - u0)))), max(2, int(round(out_size[1] * (v1 - v0)))))
        t = tick("extent", t)

    map_x, map_y = dense_map(ctrl, out_size, crop.shape, info["domain"])
    t = tick("map", t)
    out = cv2.remap(crop, map_x, map_y, cv2.INTER_CUBIC, None, cv2.BORDER_REPLICATE)
    tick("remap", t)
    return out, ctrl, info


def draw_grid(crop, ctrl, color=(255, 0, 0), every=4, thickness=None, domain=FULL, frame=None, img=None):
    """The map over the crop: rows along the lines of text, columns along the
    margins, over `domain`; with `frame` (a colour) also the edge of the
    output frame, thicker. Draws on `img` if given, else on a copy of crop."""
    img = crop.copy() if img is None else img
    h, w = crop.shape[:2]
    thickness = thickness or max(1, round(max(h, w) / 800))
    u0, u1, v0, v1 = domain
    rows = max(2, int(round(96 * (v1 - v0)))) + 1
    cols = max(2, int(round(64 * (u1 - u0)))) + 1
    m = bspline.evaluate_at(ctrl, np.linspace(v0, v1, rows), np.linspace(u0, u1, cols))
    gx, gy = from_norm(m[0], 0, w), from_norm(m[1], 0, h)

    def line(xs, ys, col, th):
        cv2.polylines(img, [np.round(np.stack([xs, ys], 1) * 4).astype(np.int32)], False, col, th,
                      cv2.LINE_AA, shift=2)
    for i in list(range(0, rows, every)) + [rows - 1]:
        line(gx[i], gy[i], color, thickness)
    for j in list(range(0, cols, every)) + [cols - 1]:
        line(gx[:, j], gy[:, j], color, thickness)
    if frame is not None:
        for xs, ys in ((gx[0], gy[0]), (gx[-1], gy[-1]), (gx[:, 0], gy[:, 0]), (gx[:, -1], gy[:, -1])):
            line(xs, ys, frame, 3 * thickness)
    return img


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("ckpt")
    ap.add_argument("inputs", nargs="+", help="photos or folders of photos")
    ap.add_argument("--out", default="out_infer")
    ap.add_argument("--overlay", action="store_true", help="also save the crop with the maps and the output frame")
    ap.add_argument("--no-refine", action="store_true", help="the network's map as it is, not fitted to the text")
    ap.add_argument("--margins", action="store_true", help="also make the left and right text edges vertical")
    ap.add_argument("--extent", default="page", choices=["page", "net"],
                    help="page: output = the whole sheet (YOLO segmentation); net: the network's frame")
    args = ap.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    net, _ = load_model(args.ckpt, device)
    teacher, _ = load_teacher()
    restore_cv_threads()
    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)
    opts = dict(teacher=teacher, refine_lines=not args.no_refine, extent=args.extent, margins=args.margins)

    paths = []
    for p in map(Path, args.inputs):
        paths += sorted(q for q in p.iterdir() if q.suffix.lower() in IMAGE_EXTENSIONS) if p.is_dir() else [p]

    # first calls pay for CUDA, cuDNN and YOLO start-up; not part of the times
    dewarp(net, np.full((640, 480, 3), 255, np.uint8), device, **opts)
    try:
        teacher.crop_page(np.zeros((640, 480, 3), np.uint8))
    except ValueError:
        pass  # no page in a black image, as expected

    times = {}
    for p in paths:
        img_bgr = cv2.imread(str(p), cv2.IMREAD_COLOR)
        t0 = time.perf_counter()
        try:
            _, crop = teacher.crop_page(img_bgr)
        except ValueError as e:
            print(f"{p.name}: no page ({e})")
            continue
        times.setdefault("yolo", []).append(time.perf_counter() - t0)
        out, ctrl, info = dewarp(net, crop, device, times, **opts)
        cv2.imwrite(str(out_dir / f"{p.stem}.jpg"), cv2.cvtColor(out, cv2.COLOR_RGB2BGR),
                    [cv2.IMWRITE_JPEG_QUALITY, 92])
        if args.overlay:
            img = draw_grid(crop, info["ctrl_net"], color=(255, 0, 0))
            if info["refine"] is not None:
                draw_grid(crop, ctrl, color=(0, 90, 255), img=img)
            draw_grid(crop, ctrl, color=(0, 90, 255), every=10**6, domain=info["domain"], frame=(255, 255, 255),
                      img=img)
            cv2.imwrite(str(out_dir / f"{p.stem}_grid.jpg"), cv2.cvtColor(img, cv2.COLOR_RGB2BGR),
                        [cv2.IMWRITE_JPEG_QUALITY, 85])
        r = info["refine"] or {}
        note = (f"lines moved {r['mean_shift_lines']:.2f} line heights in {r['iterations']} rounds"
                if r.get("applied") else f"not refined ({r.get('reason', 'off')})")
        print(f"{p.name}: crop {crop.shape[1]}x{crop.shape[0]} -> {out.shape[1]}x{out.shape[0]}; {note}; "
              f"frame u {info['domain'][0]:.2f}..{info['domain'][1]:.2f} v {info['domain'][2]:.2f}..{info['domain'][3]:.2f}",
              flush=True)

    if times:
        print("mean time per photo: " + ", ".join(f"{k} {1000 * np.mean(v):.0f} ms" for k, v in times.items())
              + f"; total {1000 * sum(np.mean(v) for v in times.values()):.0f} ms")


if __name__ == "__main__":
    main()
