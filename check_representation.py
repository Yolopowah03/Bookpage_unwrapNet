"""How finely the control grid has to be to hold the teacher's maps.

Every label is fitted by least squares with control grids of several sizes;
the error left, in px of the photo, is the best the network could ever do with
that grid. Pick the smallest grid whose p95 stays around 1-2 px.
"""
import argparse

import numpy as np

import bspline
from common import DEFAULT_DATASET
from data import Sample, usable_names

GRIDS = [(8, 6), (12, 9), (16, 12), (20, 15), (24, 18)]


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--dataset", default=str(DEFAULT_DATASET))
    args = ap.parse_args()

    names = usable_names(args.dataset)
    errs = {g: [] for g in GRIDS}
    worst = {g: (0.0, "") for g in GRIDS}
    for name in names:
        s = Sample(args.dataset, name)
        # the label in photo px; the fit is linear, so the frame does not matter
        lab = s.label.transpose(2, 0, 1) / s.scale
        for g in GRIDS:
            fit = bspline.evaluate(bspline.fit(lab, g), lab.shape[1:])
            e = np.hypot(*(fit - lab))
            errs[g].append(e.ravel())
            if e.max() > worst[g][0]:
                worst[g] = (float(e.max()), name)

    print(f"{len(names)} labels; error of the best fit, px of the photo")
    print(f"{'grid':>8} {'mean':>7} {'p95':>7} {'p99':>7} {'max':>7}  worst photo")
    for g in GRIDS:
        e = np.concatenate(errs[g])
        print(f"{g[0]:>4}x{g[1]:<3} {e.mean():7.2f} {np.percentile(e, 95):7.2f} {np.percentile(e, 99):7.2f} "
              f"{worst[g][0]:7.2f}  {worst[g][1]}")


if __name__ == "__main__":
    main()
