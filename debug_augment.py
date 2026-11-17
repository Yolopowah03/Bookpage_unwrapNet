"""Contact sheet of augmented training samples with their labels drawn on top.
The red rows must run along the lines of text and the blue columns along the
margins in every sample; if they drift, the label transform is wrong."""
import argparse

import cv2
import numpy as np
import torch

from common import DEFAULT_DATASET
from data import IMAGENET_MEAN, IMAGENET_STD, DewarpDataset, load_split


def draw(sample):
    img = sample["image"].numpy().transpose(1, 2, 0) * IMAGENET_STD + IMAGENET_MEAN
    img = np.ascontiguousarray(np.clip(img * 255, 0, 255).astype(np.uint8))
    h, w = img.shape[:2]
    lab = sample["label"].numpy()
    gx, gy = (lab[0] + 1) * 0.5 * (w - 1), (lab[1] + 1) * 0.5 * (h - 1)
    for i in list(range(0, gx.shape[0], 6)) + [gx.shape[0] - 1]:
        cv2.polylines(img, [np.round(np.stack([gx[i], gy[i]], 1) * 4).astype(np.int32)], False,
                      (255, 0, 0), 1, cv2.LINE_AA, shift=2)
    for j in list(range(0, gx.shape[1], 8)) + [gx.shape[1] - 1]:
        cv2.polylines(img, [np.round(np.stack([gx[:, j], gy[:, j]], 1) * 4).astype(np.int32)], False,
                      (0, 160, 255), 1, cv2.LINE_AA, shift=2)
    return img


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--dataset", default=str(DEFAULT_DATASET))
    ap.add_argument("--n", type=int, default=12)
    ap.add_argument("--out", default="debug_augment.jpg")
    args = ap.parse_args()

    torch.manual_seed(0)
    ds = DewarpDataset(args.dataset, load_split(args.dataset, "train"), train=True, samples_per_epoch=args.n)
    tiles = [draw(ds[i]) for i in range(args.n)]
    cols = 4
    rows = [np.hstack(tiles[r * cols:(r + 1) * cols]) for r in range(int(np.ceil(len(tiles) / cols)))]
    rows[-1] = np.hstack([rows[-1], np.zeros((rows[0].shape[0], rows[0].shape[1] - rows[-1].shape[1], 3), np.uint8)])
    cv2.imwrite(args.out, cv2.cvtColor(np.vstack(rows), cv2.COLOR_RGB2BGR))
    print("written", args.out)


if __name__ == "__main__":
    main()
