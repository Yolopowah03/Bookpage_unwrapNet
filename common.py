"""Paths and conventions shared by every bookpage_unwrapNet script.

Coordinates. A map tells, for each point of the flat page, where it is in the
photo. In the dataset it is stored in px of the original photo (pixel centres
at integers). The network works in coordinates normalized to the box it was
shown: -1 at the centre of the first pixel, +1 at the centre of the last one,
the align_corners=True convention of grid_sample.

Label grid. The teacher's map is sampled on LABEL_GRID points (rows, cols)
spread from corner to corner of its output, the first and last ones on the
corner pixels.
"""
import re
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent
APP_DIR = ROOT.parent / "App_llibres_claude_modificada_desktop"
DATA_DIR = ROOT / "data"
RUNS_DIR = ROOT / "runs"
DEFAULT_DATASET = DATA_DIR / "llibres_dataset"

LABEL_GRID = (97, 65)        # rows, cols of the sampled teacher map
IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff", ".webp"}


def to_norm(x, lo, hi):
    """px -> [-1, 1] over the pixels lo .. hi-1 (a box [lo, hi))."""
    return 2.0 * (np.asarray(x, dtype=np.float64) - lo) / (hi - 1 - lo) - 1.0


def from_norm(xn, lo, hi):
    """[-1, 1] -> px, the inverse of to_norm."""
    return lo + (np.asarray(xn, dtype=np.float64) + 1.0) * 0.5 * (hi - 1 - lo)


CV_THREADS = 16   # OpenCV threads for bookpage_unwrapNet's own resize/remap (see restore_cv_threads)


def restore_cv_threads(n=CV_THREADS):
    """ultralytics, imported by the teacher, sets OpenCV to a single thread,
    which makes the full-resolution remap ~10x slower (190 -> 20 ms). Called
    after load_teacher by inference and evaluation, not by make_dataset,
    whose labels stay exactly as the teacher made them."""
    import cv2
    cv2.setNumThreads(n)


def load_teacher():
    """The Segmentation_Auto_Lines pipeline as a module: crop_page,
    detect_page_and_spans and the YOLO models, loaded on import."""
    if str(APP_DIR) not in sys.path:
        sys.path.insert(0, str(APP_DIR))
    import app_linux_pt  # noqa: E402
    from utils import line_dewarp  # noqa: E402
    return app_linux_pt, line_dewarp


def group_of(name):
    """Pages that must not be split between train and validation: one phone
    session, one block of ten numbered images, one book."""
    m = re.match(r"^(\d{8})_\d+", name)
    if m:
        return "phone_" + m.group(1)
    m = re.match(r"^image_(\d+)$", name)
    if m:
        return "image_block_{:02d}".format(int(m.group(1)) // 10)
    m = re.match(r"^([A-Za-z]+)", name)
    return m.group(1).lower() if m else name


def read_name_list(path):
    """Names one per line, with or without the image extension; '#' starts a
    comment. Missing file -> empty set."""
    path = Path(path)
    if not path.exists():
        return set()
    names = set()
    for line in path.read_text().splitlines():
        line = line.split("#", 1)[0].strip()
        if line:
            names.add(Path(line).stem if Path(line).suffix.lower() in IMAGE_EXTENSIONS else line)
    return names
