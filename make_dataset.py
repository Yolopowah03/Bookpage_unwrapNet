"""Labels the photos with the teacher (Segmentation_Auto_Lines).

For every photo:
  inputs/<name>.jpg    the YOLO page box grown by CONTEXT on every side, with
                       the real photo around it, at most MAX_SIDE px long;
                       training crops its own box out of it
  labels/<name>.npz    the teacher's map sampled on LABEL_GRID points, in px
                       of the original photo, plus the boxes and sizes
  teacher/<name>.jpg   the teacher's flattened page, reduced, for comparisons
  previews/<name>.jpg  the label grid drawn on the input, next to the teacher's
                       output: the rows have to follow the lines of text
  meta/<name>.json     status and numbers of every photo, failures included
  index.csv            all the meta files in one table

Photos already labelled are skipped unless --overwrite, so a grown folder only
costs the new photos. Run with the GPU picked through CUDA_VISIBLE_DEVICES.
"""
import argparse
import contextlib
import io
import json
import time
from pathlib import Path

import cv2
import numpy as np
import pandas as pd
from scipy.ndimage import map_coordinates

from common import DEFAULT_DATASET, IMAGE_EXTENSIONS, LABEL_GRID, ROOT, group_of, load_teacher, read_name_list

CONTEXT = 0.10           # input box = YOLO box grown by this fraction of its size per side
MAX_SIDE = 1024          # longest side of the stored input
TEACHER_MAX_SIDE = 1600  # longest side of the stored teacher output
PREVIEW_HEIGHT = 900


def sample_map(map_x, map_y, grid):
    """The teacher's map at grid (rows, cols) points from corner to corner of
    its output, bilinear between its pixels."""
    h, w = map_x.shape
    ys = np.linspace(0, h - 1, grid[0])
    xs = np.linspace(0, w - 1, grid[1])
    yy, xx = np.meshgrid(ys, xs, indexing="ij")
    coords = np.stack([yy.ravel(), xx.ravel()])
    sx = map_coordinates(map_x.astype(np.float64), coords, order=1).reshape(grid)
    sy = map_coordinates(map_y.astype(np.float64), coords, order=1).reshape(grid)
    return np.stack([sx, sy])


def context_box(box, shape, frac):
    x0, y0, x1, y1 = box
    dx, dy = frac * (x1 - x0), frac * (y1 - y0)
    return (int(max(0, np.floor(x0 - dx))), int(max(0, np.floor(y0 - dy))),
            int(min(shape[1], np.ceil(x1 + dx))), int(min(shape[0], np.ceil(y1 + dy))))


def draw_preview(ctx_img, label_px, ctx_box, scale, teacher_out):
    """Label rows and columns over the input, the teacher's output beside it."""
    img = ctx_img.copy()
    # photo px -> stored input px (cv2.resize places pixel centres this way)
    gx = (label_px[0] - ctx_box[0] + 0.5) * scale - 0.5
    gy = (label_px[1] - ctx_box[1] + 0.5) * scale - 0.5
    rows, cols = gx.shape
    step_r, step_c = max(1, rows // 24), max(1, cols // 16)
    for i in list(range(0, rows, step_r)) + [rows - 1]:
        pts = np.round(np.stack([gx[i], gy[i]], 1) * 4).astype(np.int32)
        cv2.polylines(img, [pts], False, (255, 0, 0), 1, cv2.LINE_AA, shift=2)
    for j in list(range(0, cols, step_c)) + [cols - 1]:
        pts = np.round(np.stack([gx[:, j], gy[:, j]], 1) * 4).astype(np.int32)
        cv2.polylines(img, [pts], False, (0, 160, 255), 1, cv2.LINE_AA, shift=2)

    def fit_h(a):
        return cv2.resize(a, (max(1, round(a.shape[1] * PREVIEW_HEIGHT / a.shape[0])), PREVIEW_HEIGHT),
                          interpolation=cv2.INTER_AREA)
    return np.hstack([fit_h(img), np.full((PREVIEW_HEIGHT, 8, 3), 255, np.uint8), fit_h(teacher_out)])


def resize_max(img, max_side):
    s = min(1.0, max_side / max(img.shape[:2]))
    if s >= 1.0:
        return img, 1.0
    size = (round(img.shape[1] * s), round(img.shape[0] * s))
    # the exact factor per axis after rounding; they differ by < 1 px over the image
    return cv2.resize(img, size, interpolation=cv2.INTER_AREA), size[0] / img.shape[1]


def label_one(path, name, out_dir, teacher, line_dewarp):
    meta = {"name": name, "source": str(path), "group": group_of(name)}
    t0 = time.perf_counter()
    log = io.StringIO()
    try:
        img_bgr = cv2.imread(str(path), cv2.IMREAD_COLOR)
        if img_bgr is None:
            raise ValueError("unreadable image")
        with contextlib.redirect_stdout(log):
            img_rgb, crop, box = teacher.crop_page(img_bgr, return_box=True)
            small, cs, pagemask, _, _, boxes = teacher.detect_page_and_spans(crop)
            out, _, info = line_dewarp.dewarp_lines(crop, small, boxes, cs, pagemask, return_info=True)
    except Exception as e:  # the teacher gives up on this page: recorded, not labelled
        meta.update(status="failed", reason=str(e), t_teacher=round(time.perf_counter() - t0, 2),
                    log=log.getvalue()[-2000:])
        return meta

    x0, y0, x1, y1 = (int(v) for v in box)
    label_px = sample_map(info["map_x"], info["map_y"], LABEL_GRID)
    label_px[0] += x0
    label_px[1] += y0

    cbox = context_box((x0, y0, x1, y1), img_rgb.shape, CONTEXT)
    ctx_img, scale = resize_max(img_rgb[cbox[1]:cbox[3], cbox[0]:cbox[2]], MAX_SIDE)
    teacher_small, _ = resize_max(out, TEACHER_MAX_SIDE)

    out_h, out_w = info["map_x"].shape
    np.savez_compressed(
        out_dir / "labels" / f"{name}.npz",
        label_px=label_px.astype(np.float32),     # (2, rows, cols): x, y in photo px
        yolo_box=np.array([x0, y0, x1, y1], np.float64),
        ctx_box=np.array(cbox, np.float64),       # stored input = this box of the photo
        ctx_scale=np.float64(scale),              # stored input px per photo px
        photo_size=np.array(img_rgb.shape[1::-1], np.int64),
        out_size=np.array([out_w, out_h], np.int64),
    )
    cv2.imwrite(str(out_dir / "inputs" / f"{name}.jpg"), cv2.cvtColor(ctx_img, cv2.COLOR_RGB2BGR),
                [cv2.IMWRITE_JPEG_QUALITY, 95])
    cv2.imwrite(str(out_dir / "teacher" / f"{name}.jpg"), cv2.cvtColor(teacher_small, cv2.COLOR_RGB2BGR),
                [cv2.IMWRITE_JPEG_QUALITY, 92])
    preview = draw_preview(ctx_img, label_px, cbox, scale, teacher_small)
    cv2.imwrite(str(out_dir / "previews" / f"{name}.jpg"), cv2.cvtColor(preview, cv2.COLOR_RGB2BGR),
                [cv2.IMWRITE_JPEG_QUALITY, 85])

    status = "ok" if info["n_folds_out"] == 0 else "rejected_auto"
    meta.update(status=status, reason="map folds over in the output" if status != "ok" else "",
                crop_w=x1 - x0, crop_h=y1 - y0, out_w=int(out_w), out_h=int(out_h),
                n_guides=info["n_guides"], n_lines=info["n_lines"], n_folds=info["n_folds"],
                n_folds_out=info["n_folds_out"], t_teacher=round(time.perf_counter() - t0, 2))
    return meta


def write_index(out_dir):
    rows = [json.loads(p.read_text()) for p in sorted((out_dir / "meta").glob("*.json"))]
    df = pd.DataFrame(rows).drop(columns=["log"], errors="ignore")
    manual = read_name_list(out_dir / "rejected.txt")
    df["manual_reject"] = df["name"].isin(manual)
    df.to_csv(out_dir / "index.csv", index=False)
    return df


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("inputs", nargs="*", default=[str(ROOT.parent / "llibres")],
                    help="folders (or files) of photos; default: llibres/")
    ap.add_argument("--out", default=str(DEFAULT_DATASET))
    ap.add_argument("--overwrite", action="store_true", help="relabel photos already in the dataset")
    args = ap.parse_args()

    out_dir = Path(args.out)
    for sub in ("inputs", "labels", "teacher", "previews", "meta"):
        (out_dir / sub).mkdir(parents=True, exist_ok=True)

    paths = []
    for p in map(Path, args.inputs):
        paths += sorted(q for q in p.iterdir() if q.suffix.lower() in IMAGE_EXTENSIONS) if p.is_dir() else [p]
    names = {}
    for p in paths:
        if p.stem in names:
            raise SystemExit(f"two photos named {p.stem}: {names[p.stem]} and {p}; rename one")
        names[p.stem] = p

    todo = [(n, p) for n, p in names.items()
            if args.overwrite or not (out_dir / "meta" / f"{n}.json").exists()]
    print(f"{len(names)} photos, {len(todo)} to label", flush=True)
    if todo:
        teacher, line_dewarp = load_teacher()
    for k, (name, path) in enumerate(todo, 1):
        meta = label_one(path, name, out_dir, teacher, line_dewarp)
        (out_dir / "meta" / f"{name}.json").write_text(json.dumps(meta, indent=1))
        print(f"[{k}/{len(todo)}] {name}: {meta['status']} {meta.get('reason', '')} ({meta['t_teacher']} s)",
              flush=True)

    df = write_index(out_dir)
    status = df["status"].where(~df["manual_reject"], "rejected_manual")
    print(status.value_counts().to_string())


if __name__ == "__main__":
    main()
