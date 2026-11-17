"""Training samples: the network's input and the teacher's map in its frame.

Every input is cut out of the stored image by a quadrilateral and warped onto
the network's input size by a homography (make_input). Without augmentation
the quadrilateral is the YOLO box, exactly what inference does with the crop;
with it, the box is moved, scaled, rotated and slanted. The label needs no new
teacher run: its points are where the page is in the photo, so the same
homography takes them into the new input.
"""
import json
from pathlib import Path

import cv2
import numpy as np
import pandas as pd
import torch

from common import read_name_list

IMAGENET_MEAN = np.array([0.485, 0.456, 0.406], np.float32)
IMAGENET_STD = np.array([0.229, 0.224, 0.225], np.float32)
INPUT_SIZE = (512, 384)  # rows, cols of the network input

AUG = dict(
    edge_jitter=0.06,    # each side of the box moves up to this fraction of the box size
    rotate_deg=8.0,
    corner_jitter=0.02,  # perspective: each corner moves up to this fraction of the box size
    photometric=True,
)


def corner_quad(x0, y0, x1, y1):
    """Quadrilateral TL, TR, BR, BL through the centres of the corner pixels."""
    return np.array([[x0, y0], [x1, y0], [x1, y1], [x0, y1]], np.float64)


def make_input(img, quad, size=INPUT_SIZE):
    """Warps the quadrilateral `quad` (TL, TR, BR, BL in px of img, through
    the centres of the corner pixels) onto a size (rows, cols) image, corner
    pixel centre to corner pixel centre. Returns it and H, input px -> img px.

    A large reduction is done first with INTER_AREA so that the warp does not
    alias the text."""
    h, w = size
    side = 0.5 * (np.linalg.norm(quad[3] - quad[0]) + np.linalg.norm(quad[2] - quad[1]))
    A = np.eye(3)
    shrink = side / (h - 1)
    if shrink > 1.5:
        new = (max(1, round(img.shape[1] / shrink)), max(1, round(img.shape[0] / shrink)))
        fx, fy = new[0] / img.shape[1], new[1] / img.shape[0]
        img = cv2.resize(img, new, interpolation=cv2.INTER_AREA)
        quad = (quad + 0.5) * np.array([fx, fy]) - 0.5
        # reduced px -> original px
        A = np.array([[1 / fx, 0, 0.5 / fx - 0.5], [0, 1 / fy, 0.5 / fy - 0.5], [0, 0, 1]])
    dst = corner_quad(0, 0, w - 1, h - 1)
    H = cv2.getPerspectiveTransform(dst.astype(np.float32), quad.astype(np.float32)).astype(np.float64)
    out = cv2.warpPerspective(img, H, (w, h), flags=cv2.INTER_LINEAR | cv2.WARP_INVERSE_MAP,
                              borderMode=cv2.BORDER_REPLICATE)
    return out, A @ H


def apply_h(H, pts):
    """(..., 2) points through the homography H."""
    p = np.asarray(pts, np.float64)
    q = np.concatenate([p, np.ones(p.shape[:-1] + (1,))], -1) @ H.T
    return q[..., :2] / q[..., 2:3]


def to_tensor(img):
    x = (img.astype(np.float32) / 255.0 - IMAGENET_MEAN) / IMAGENET_STD
    return torch.from_numpy(x.transpose(2, 0, 1).copy())


def photometric(img, rng):
    """Light, colour, shadow, blur, noise and compression of a phone photo."""
    x = img.astype(np.float32)
    if rng.random() < 0.8:  # brightness, contrast
        x = x * rng.uniform(0.7, 1.3) + rng.uniform(-30, 30)
    if rng.random() < 0.5:  # colour temperature
        x = x * rng.uniform(0.85, 1.15, size=3)
    if rng.random() < 0.5:  # gamma
        x = 255.0 * (np.clip(x, 0, 255) / 255.0) ** rng.uniform(0.7, 1.5)
    h, w = x.shape[:2]
    if rng.random() < 0.5:  # shadow falling off across the page in some direction
        a = rng.uniform(0, 2 * np.pi)
        yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
        t = (np.cos(a) * xx / w + np.sin(a) * yy / h)
        t = (t - t.min()) / max(1e-6, np.ptp(t))
        x = x * (1.0 - rng.uniform(0.2, 0.5) * t)[..., None]
    if rng.random() < 0.3:  # the spine's shadow, a soft vertical band
        cx, wid = rng.uniform(0, w), rng.uniform(0.03, 0.15) * w
        band = np.exp(-0.5 * ((np.arange(w) - cx) / wid) ** 2).astype(np.float32)
        x = x * (1.0 - rng.uniform(0.2, 0.6) * band)[None, :, None]
    if rng.random() < 0.1:
        x = np.repeat(x.mean(axis=2, keepdims=True), 3, axis=2)
    x = np.clip(x, 0, 255).astype(np.uint8)
    if rng.random() < 0.3:
        x = cv2.GaussianBlur(x, (0, 0), rng.uniform(0.3, 1.5))
    elif rng.random() < 0.15:  # motion blur
        k = int(rng.integers(3, 8))
        ker = np.zeros((k, k), np.float32)
        ker[k // 2] = 1.0 / k
        ker = cv2.warpAffine(ker, cv2.getRotationMatrix2D(((k - 1) / 2, (k - 1) / 2), rng.uniform(0, 180), 1), (k, k))
        x = cv2.filter2D(x, -1, ker / max(1e-6, ker.sum()))
    if rng.random() < 0.4:
        x = np.clip(x + rng.normal(0, rng.uniform(2, 8), x.shape), 0, 255).astype(np.uint8)
    if rng.random() < 0.4:
        ok, enc = cv2.imencode(".jpg", x, [cv2.IMWRITE_JPEG_QUALITY, int(rng.integers(40, 95))])
        x = cv2.imdecode(enc, cv2.IMREAD_UNCHANGED)
    return x


def jitter_quad(quad, rng, aug):
    """The box moved, scaled, rotated and slanted, as a quadrilateral."""
    q = quad.copy()
    bw = np.linalg.norm(q[1] - q[0])
    bh = np.linalg.norm(q[3] - q[0])
    j = aug["edge_jitter"]
    dl, dr = rng.uniform(-j, j, 2) * bw
    dt, db = rng.uniform(-j, j, 2) * bh
    q += np.array([[-dl, -dt], [dr, -dt], [dr, db], [-dl, db]])
    c = rng.uniform(-aug["corner_jitter"], aug["corner_jitter"], (4, 2)) * np.array([bw, bh])
    q += c
    a = np.deg2rad(rng.uniform(-aug["rotate_deg"], aug["rotate_deg"]))
    R = np.array([[np.cos(a), -np.sin(a)], [np.sin(a), np.cos(a)]])
    m = q.mean(axis=0)
    return (q - m) @ R.T + m


class Sample(object):
    """One labelled photo: the stored input image, and the label and YOLO box
    in px of that image."""

    def __init__(self, dataset_dir, name):
        d = np.load(Path(dataset_dir) / "labels" / f"{name}.npz")
        self.name = name
        self.path = Path(dataset_dir) / "inputs" / f"{name}.jpg"
        s = float(d["ctx_scale"])
        cx0, cy0 = d["ctx_box"][:2]

        def to_ctx(x, y):  # photo px -> stored px (cv2.resize places pixel centres this way)
            return (x - cx0 + 0.5) * s - 0.5, (y - cy0 + 0.5) * s - 0.5

        lx, ly = to_ctx(d["label_px"][0].astype(np.float64), d["label_px"][1].astype(np.float64))
        self.label = np.stack([lx, ly], -1)                       # (rows, cols, 2)
        x0, y0, x1, y1 = d["yolo_box"]
        self.box_quad = corner_quad(*to_ctx(x0, y0), *to_ctx(x1 - 1, y1 - 1))
        self.scale = s                                            # stored px per photo px
        self.crop_size = np.array([x1 - x0, y1 - y0], np.float64)  # photo px
        self.out_size = d["out_size"].astype(np.float64)          # teacher output, px

    def image(self):
        img = cv2.imread(str(self.path), cv2.IMREAD_COLOR)
        return cv2.cvtColor(img, cv2.COLOR_BGR2RGB)


def usable_names(dataset_dir):
    """Labelled photos the teacher did well on and nobody rejected by hand."""
    dataset_dir = Path(dataset_dir)
    df = pd.read_csv(dataset_dir / "index.csv")
    bad = read_name_list(dataset_dir / "rejected.txt")
    return sorted(n for n in df.loc[df["status"] == "ok", "name"] if n not in bad)


def load_split(dataset_dir, split):
    dataset_dir = Path(dataset_dir)
    splits = json.loads((dataset_dir / "splits.json").read_text())
    if split not in splits:
        raise SystemExit(f"no {split} split in {dataset_dir / 'splits.json'}; rerun make_splits.py")
    ok = set(usable_names(dataset_dir))
    return [n for n in splits[split] if n in ok]


class DewarpDataset(torch.utils.data.Dataset):
    """train=True: `samples_per_epoch` random photos, each with new augmentations.
    train=False: every photo once, the plain YOLO box, as in inference."""

    def __init__(self, dataset_dir, names, train, samples_per_epoch=2000, aug=AUG, size=INPUT_SIZE):
        self.samples = [Sample(dataset_dir, n) for n in names]
        self.train = train
        self.samples_per_epoch = samples_per_epoch
        self.aug = aug
        self.size = size

    def __len__(self):
        return self.samples_per_epoch if self.train else len(self.samples)

    def __getitem__(self, idx):
        if self.train:
            rng = np.random.default_rng([torch.initial_seed() % 2**32, idx])
            s = self.samples[int(rng.integers(len(self.samples)))]
        else:
            rng = None
            s = self.samples[idx]
        img = s.image()

        quad = s.box_quad
        if self.train and self.aug:
            quad = jitter_quad(quad, rng, self.aug)
        x, H = make_input(img, quad, self.size)
        if self.train and self.aug and self.aug.get("photometric"):
            x = photometric(x, rng)

        # label: stored px -> input px -> [-1, 1]
        pts = apply_h(np.linalg.inv(H), s.label)
        h, w = self.size
        label = np.stack([2 * pts[..., 0] / (w - 1) - 1, 2 * pts[..., 1] / (h - 1) - 1])

        # size of the box the network sees, in photo px (mean of opposite sides)
        qw = 0.5 * (np.linalg.norm(quad[1] - quad[0]) + np.linalg.norm(quad[2] - quad[3])) / s.scale
        qh = 0.5 * (np.linalg.norm(quad[3] - quad[0]) + np.linalg.norm(quad[2] - quad[1])) / s.scale
        box = np.array([qw, qh])
        return {
            "image": to_tensor(x),
            "label": torch.from_numpy(label.astype(np.float32)),
            "log_size": torch.from_numpy(np.log(s.out_size / box).astype(np.float32)),
            "half_box": torch.from_numpy((0.5 * box).astype(np.float32)),  # photo px per unit
            "name": s.name,
        }
