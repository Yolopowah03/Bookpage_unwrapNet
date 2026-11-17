"""Cheap corrections of the network's map at inference, no network involved.

refine_lines   On a flat page every line of text sits at the same height in
               every vertical strip. The page is flattened at low resolution
               with the network's map, the height of the lines is compared
               between neighbouring strips (correlation of their ink profiles),
               and the map is shifted vertically by a smooth field d(u, v) that
               makes them match: new_map(u, v) = map(u, v + d(u, v)).
               Optionally (margins=True) the same in horizontal: the left and
               right edges of the text are made vertical.
page_extent    The network's map covers the frame the teacher chose (text plus
               fixed margins), which it has to guess. Instead, the map is
               continued past that frame (bspline.basis_ext) and every side of
               the output is moved until it meets the edge of the sheet given
               by the YOLO page segmentation.
line_residual  How far the lines of a flat page are from straight, in line
               heights: the same measurement as refine_lines, as a metric.

Coordinates: (u, v) in [0, 1] are the parameters of the B-spline, u across
the output, v down it. The controls give the crop in [-1, 1] (common.from_norm).
"""
import cv2
import numpy as np
from scipy.ndimage import gaussian_filter1d, uniform_filter1d

import bspline
from common import from_norm

PREVIEW_WIDTH = 500      # px of the low-resolution flat page the lines are measured on
N_STRIPS = 16            # vertical strips compared with their neighbours
MIN_NCC = 0.3            # weaker correlations between neighbouring strips are not trusted
FIELD_GRID = (10, 8)     # controls (rows, cols) of the correction field: smoother than the map
FIELD_SMOOTH = 0.3        # weight of the curvature penalty of the correction field
FIELD_DAMP = 0.05         # weight of the slope penalty: no data -> no correction, not a ramp
MIN_POINTS = 24          # fewer trusted measurements than this and the map is left as it is
ITERATIONS = 3
TAPER_LINES = 4.0         # line heights over which the correction fades out away from the text
STOP_SHIFT = 0.03         # mean line shift (line heights) below which no further round is run


# ---------------------------------------------------------------- low-res page

def preview_map(ctrl, out_size, crop_shape, width=PREVIEW_WIDTH, domain=(0, 1, 0, 1)):
    """Map of a low-resolution flat page: (map_x, map_y) in px of the crop,
    and the preview size (w, h)."""
    out_w, out_h = out_size
    pw = int(min(width, out_w))
    ph = max(8, int(round(pw * out_h / out_w)))
    u0, u1, v0, v1 = domain
    h, w = crop_shape[:2]
    bv = bspline.basis_ext(ctrl.shape[1], np.linspace(v0, v1, ph)).astype(np.float32)
    bu_t = bspline.basis_ext(ctrl.shape[2], np.linspace(u0, u1, pw)).T.astype(np.float32).copy()
    c = ctrl.astype(np.float32)
    # [-1, 1] -> px (common.from_norm) folded into the controls: the rows of the basis sum to 1
    map_x = (bv @ ((c[0] + 1) * (0.5 * (w - 1)))) @ bu_t
    map_y = (bv @ ((c[1] + 1) * (0.5 * (h - 1)))) @ bu_t
    return map_x, map_y, (pw, ph)


class Shrunk(object):
    """The crop reduced once to about the preview's scale, with its ink mask
    and page mask, reused by every iteration: each one only warps the ink."""

    def __init__(self, crop, out_size, page=None):
        f = min(1.0, 1.2 * PREVIEW_WIDTH / max(1, out_size[0]))
        size = (max(1, round(crop.shape[1] * f)), max(1, round(crop.shape[0] * f)))
        self.fx, self.fy = size[0] / crop.shape[1], size[1] / crop.shape[0]
        gray = cv2.cvtColor(cv2.resize(crop, size, interpolation=cv2.INTER_AREA), cv2.COLOR_RGB2GRAY)
        pmask = None
        if page is not None:
            pmask = cv2.resize(page[0], size, interpolation=cv2.INTER_NEAREST)
        self.ink = ink_mask(gray, pmask)

    def flatten(self, map_x, map_y):
        """Flat ink mask for a map in px of the crop."""
        mx = (map_x + 0.5) * self.fx - 0.5
        my = (map_y + 0.5) * self.fy - 0.5
        return cv2.remap(self.ink, mx, my, cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT, borderValue=0)


def ink_mask(gray, page=None):
    """Text strokes as floats 0/1: adaptive threshold (as auto_dewarp.get_mask),
    nothing off the sheet, and no blobs much taller than a letter (pictures,
    the shadow at the edge of the page)."""
    ink = cv2.adaptiveThreshold(gray, 255, cv2.ADAPTIVE_THRESH_MEAN_C, cv2.THRESH_BINARY_INV, 31, 12)
    if page is not None:
        ink[cv2.erode(page, np.ones((7, 7), np.uint8)) == 0] = 0
    n, labels, stats, _ = cv2.connectedComponentsWithStats(ink, connectivity=8)
    if n > 2:
        hgt = stats[1:, cv2.CC_STAT_HEIGHT]
        big = hgt[stats[1:, cv2.CC_STAT_AREA] >= 4]
        if len(big):
            limit = 3.0 * max(3.0, float(np.median(big)))
            drop = np.zeros(n, bool)
            drop[1:] = (hgt > limit) | (stats[1:, cv2.CC_STAT_WIDTH] > 0.6 * ink.shape[1])
            ink[drop[labels]] = 0
    return ink.astype(np.float32) / 255.0


def line_pitch(ink):
    """Distance between lines of text, px, from the autocorrelation of the
    page's row profile: past the central lobe (its first minimum), the
    highest peak. None if there is no clear periodicity."""
    g = ink.mean(axis=1).astype(np.float64)
    g = g - g.mean()
    if not np.any(g):
        return None
    n = len(g)
    ac = np.correlate(g, g, mode="full")[n - 1:]
    ac /= ac[0] + 1e-12
    hi = max(8, n // 4)
    m = 1
    while m < hi - 1 and ac[m + 1] < ac[m]:
        m += 1
    if m >= hi - 2:
        return None
    k = m + int(np.argmax(ac[m:hi]))
    if k <= m or k >= hi - 1 or ac[k] < 0.1 or ac[k] - ac[m] < 0.1:
        return None
    # the highest peak can be a multiple of the pitch (paragraphs, alternating
    # line shapes): take the smallest divisor with a clear peak of its own
    for div in (4, 3, 2):
        lo_, hi_ = int(np.floor(k / div * 0.85)), int(np.ceil(k / div * 1.15)) + 1
        if lo_ < 3:
            continue
        j = lo_ + int(np.argmax(ac[lo_:hi_]))
        if lo_ < j < hi_ - 1 and ac[j] >= ac[j - 1] and ac[j] >= ac[j + 1] and ac[j] > 0.6 * ac[k]:
            k = j
            break
    a, b, c = ac[k - 1], ac[k], ac[k + 1]
    den = a - 2 * b + c
    return float(k + (0.5 * (a - c) / den if den != 0 else 0.0))


# ------------------------------------------------------- vertical: line heights

def strip_profiles(ink, n_strips, pitch):
    """Band-passed ink profile of every strip (rows x strips): one bump per line."""
    h, w = ink.shape
    edges = np.linspace(0, w, n_strips + 1).astype(int)
    prof = np.stack([ink[:, edges[s]:edges[s + 1]].mean(axis=1) for s in range(n_strips)], axis=1).astype(np.float32)
    fine = gaussian_filter1d(prof, max(0.7, pitch / 8), axis=0)
    coarse = gaussian_filter1d(prof, max(2.0, pitch), axis=0)
    centres = 0.5 * (edges[:-1] + edges[1:])
    return fine - coarse, centres


def pair_shifts(A, B, pitch):
    """Shift of every column of B against the same column of A at every row
    (B(y + d) ~ A(y)), with its normalized correlation, over a window of ~3
    lines and |d| < pitch / 2. All columns and lags at once."""
    n = A.shape[0]
    win = max(3, int(round(3 * pitch)))
    lag = max(1, int(0.45 * pitch))
    lags = np.arange(-lag, lag + 1)
    Bp = np.pad(B, ((lag, lag), (0, 0)))
    Bs = np.stack([Bp[lag + d:lag + d + n] for d in lags])           # (lags, rows, cols)
    ea = uniform_filter1d(A * A, win, axis=0)
    num = uniform_filter1d(A[None] * Bs, win, axis=1)
    eb = uniform_filter1d(Bs * Bs, win, axis=1)
    corr = num / np.sqrt(np.maximum(ea[None] * eb, 0) + 1e-12)
    k = np.argmax(corr, axis=0)
    best = np.take_along_axis(corr, k[None], 0)[0]
    shift = lags[k].astype(np.float64)
    inner = (k > 0) & (k < len(lags) - 1)
    kc = np.clip(k, 1, len(lags) - 2)
    c0 = np.take_along_axis(corr, (kc - 1)[None], 0)[0]
    c1 = np.take_along_axis(corr, kc[None], 0)[0]
    c2 = np.take_along_axis(corr, (kc + 1)[None], 0)[0]
    den = c0 - 2 * c1 + c2
    sub = np.where(den != 0, 0.5 * (c0 - c2) / np.where(den != 0, den, 1.0), 0.0)
    shift = np.where(inner, shift + np.clip(sub, -0.5, 0.5), shift)
    # the edge of the lag range means "further than allowed": not trusted
    best = np.where(inner, best, 0.0)
    return shift, best


def line_shift_field(ink, pitch, n_strips=N_STRIPS):
    """Where each line is, in every strip, against the strip with the most ink:
    points (u, v) in [0, 1] of the flat page, displacement d in px (the line
    that is at height y in the reference strip is at y + d in this one), and
    weights. Followed strip by strip outwards, so a strip is compared with its
    neighbour at the height the line has reached there."""
    h, w = ink.shape
    # rows decimated to ~10 per line: 4x cheaper correlations, the parabola keeps sub-row precision
    f = max(1, int(pitch // 10))
    if f > 1:
        ink = ink[:(h // f) * f].reshape(h // f, f, w).mean(axis=1)
    out = _line_shift_field(ink, pitch / f, n_strips)
    pts_u, pts_v, vals, wts = out
    hd = ink.shape[0]
    # back to rows of the full preview: v keeps its [0, 1] meaning over the decimated rows
    return pts_u, pts_v * (hd - 1) * f / max(1, h - 1), vals * f, wts


def _line_shift_field(ink, pitch, n_strips):
    h, w = ink.shape
    prof, centres = strip_profiles(ink, n_strips, pitch)
    fwd = pair_shifts(prof[:, :-1], prof[:, 1:], pitch)   # column s: strip s+1 against s
    # strip s against s+1, read at the height in strip s+1: the same shift
    # reversed (exact up to how much the shift changes over one shift, tiny)
    rev = (-fwd[0], fwd[1])
    energy = np.sqrt(np.maximum(uniform_filter1d(prof ** 2, max(3, int(round(3 * pitch))), axis=0), 0))
    ref = int(np.argmax(energy.sum(axis=0)))

    ys = np.arange(0.5 * pitch, h - 0.5 * pitch, 0.5 * pitch)
    pts_u, pts_v, vals, wts = [], [], [], []
    e_scale = np.percentile(energy[energy > 0], 90) if np.any(energy > 0) else 1.0
    for direction, chain in ((1, range(ref, n_strips - 1)), (-1, range(ref, 0, -1))):
        d = np.zeros(len(ys))
        alive = np.ones(len(ys), bool)
        for s in chain:
            col = s if direction == 1 else s - 1
            shift, ncc = (fwd if direction == 1 else rev)[0][:, col], (fwd if direction == 1 else rev)[1][:, col]
            nxt = s + direction
            y_here = np.clip(np.round(ys + d).astype(int), 0, h - 1)
            step = shift[y_here]
            ok = alive & (ncc[y_here] >= MIN_NCC)
            alive = ok
            d = d + np.where(ok, step, 0.0)
            y_next = np.clip(np.round(ys + d).astype(int), 0, h - 1)
            weight = ncc[y_here] ** 2 * np.minimum(energy[y_here, s], energy[y_next, nxt]) / e_scale
            keep = ok & (weight > 0)
            pts_u += list(np.full(keep.sum(), centres[nxt] / max(1, w - 1)))
            pts_v += list(ys[keep] / max(1, h - 1))
            vals += list(d[keep])
            wts += list(weight[keep])
    # the reference strip itself: no displacement, wherever it has ink
    y_idx = np.clip(np.round(ys).astype(int), 0, h - 1)
    ref_w = energy[y_idx, ref] / e_scale
    keep = ref_w > 0.05
    pts_u += list(np.full(keep.sum(), centres[ref] / max(1, w - 1)))
    pts_v += list(ys[keep] / max(1, h - 1))
    vals += [0.0] * int(keep.sum())
    wts += list(ref_w[keep])
    return np.array(pts_u), np.array(pts_v), np.array(vals), np.array(wts)


def _diff_penalty(n, order):
    return np.diff(np.eye(n), n=order, axis=0) if n > order else np.zeros((0, n))


def fit_field(u, v, val, wt, grid=None, smooth=None, damp=None):
    """Weighted least-squares B-spline surface through scattered values, with
    penalties on its curvature and slope so that, away from the data, it
    flattens out instead of shooting off. Returns its controls (Kv, Ku)."""
    kv, ku = grid or FIELD_GRID
    smooth = FIELD_SMOOTH if smooth is None else smooth
    damp = FIELD_DAMP if damp is None else damp
    bv = bspline.basis_ext(kv, v)
    bu = bspline.basis_ext(ku, u)
    A = (bv[:, :, None] * bu[:, None, :]).reshape(len(u), -1)
    w = wt / (wt.mean() + 1e-12)
    pens = []
    for order, lam in ((2, smooth), (1, damp)):
        dv, du = _diff_penalty(kv, order), _diff_penalty(ku, order)
        pens += [np.sqrt(lam) * np.kron(dv, np.eye(ku)), np.sqrt(lam) * np.kron(np.eye(kv), du)]
    P = np.vstack(pens)
    lhs = A.T @ (A * w[:, None]) + P.T @ P + 1e-6 * np.eye(kv * ku)
    rhs = A.T @ (w * val)
    return np.linalg.solve(lhs, rhs).reshape(kv, ku)


def field_grid(c, shape):
    """The fitted field on a (rows, cols) grid of parameters, corner to corner."""
    return bspline.basis_cached(c.shape[0], shape[0]) @ c @ bspline.basis_cached(c.shape[1], shape[1]).T


def compose(ctrl, du, dv, grid=(97, 65)):
    """Controls of new_map(u, v) = map(u + du(u, v), v + dv(u, v)), du and dv
    given on a grid of (rows, cols) parameters, refitted to the control grid."""
    vv, uu = np.meshgrid(np.linspace(0, 1, grid[0]), np.linspace(0, 1, grid[1]), indexing="ij")
    m = bspline.evaluate_points(ctrl, vv + dv, uu + du)
    return bspline.fit(m, ctrl.shape[1:])


# ---------------------------------------------------- horizontal: text margins

def margin_field(ink, pitch, n_ctrl=8):
    """Horizontal displacement that makes the left and right edges of the
    text vertical: e_left(v), e_right(v) in px as 1D B-spline controls, and
    the text block's edges (u_left, u_right) in [0, 1]; None if unclear."""
    h, w = ink.shape
    band = max(2, int(round(pitch)))
    xl, xr, yv = [], [], []
    for y0 in range(0, h - band, band):
        col = ink[y0:y0 + band].sum(axis=0)
        tot = col.sum()
        if tot < 0.02 * band * w:
            continue
        c = np.cumsum(col) / tot
        xl.append(np.searchsorted(c, 0.01))
        xr.append(np.searchsorted(c, 0.99))
        yv.append((y0 + 0.5 * band) / max(1, h - 1))
    if len(yv) < 6:
        return None
    xl, xr, yv = np.array(xl, float), np.array(xr, float), np.array(yv)
    out = []
    for x, side in ((xl, -1), (xr, 1)):
        med = np.median(x)
        # indents (left) and short last lines of paragraphs (right) are not the margin
        ok = np.abs(x - med) < 0.4 * pitch if side < 0 else (x > med - 0.4 * pitch) & (x < med + 0.4 * pitch)
        if ok.sum() < 6:
            return None
        bv = bspline.basis_ext(n_ctrl, yv[ok])
        D = _diff_penalty(n_ctrl, 2)
        c = np.linalg.solve(bv.T @ bv + FIELD_SMOOTH * D.T @ D + 0.3 * _diff_penalty(n_ctrl, 1).T
                            @ _diff_penalty(n_ctrl, 1) + 1e-6 * np.eye(n_ctrl), bv.T @ (x[ok] - med))
        out.append((c, med / max(1, w - 1)))
    (cl, ul), (cr, ur) = out
    if ur - ul < 0.2:
        return None
    return cl, cr, ul, ur


def text_taper(uu, vv, box, du, dv):
    """1 inside the text block `box` (u0, u1, v0, v1), falling smoothly to 0
    over du, dv (parameters) outside it: slowly enough not to fold the map."""
    if box is None:
        return np.ones_like(uu)
    u0, u1, v0, v1 = box

    def ramp(dist, width):
        t = np.clip(1 - dist / max(width, 1e-6), 0, 1)
        return t * t * (3 - 2 * t)
    return (ramp(np.maximum(0, np.maximum(u0 - uu, uu - u1)), du)
            * ramp(np.maximum(0, np.maximum(v0 - vv, vv - v1)), dv))


def map_folds(ctrl, box=None, grid=(97, 65), severe=-0.1):
    """Folded cells of the map of `ctrl` that matter: inside the text block
    `box` (u0, u1, v0, v1), where they would mirror letters, or anywhere if
    clearly folded (Jacobian below `severe` times the median cell's). A
    barely degenerate cell in a blank margin is not worth a whole round."""
    m = bspline.evaluate_at(ctrl, np.linspace(0, 1, grid[0]), np.linspace(0, 1, grid[1]))
    xu, yu = m[0, :-1, 1:] - m[0, :-1, :-1], m[1, :-1, 1:] - m[1, :-1, :-1]
    xv, yv = m[0, 1:, :-1] - m[0, :-1, :-1], m[1, 1:, :-1] - m[1, :-1, :-1]
    det = xu * yv - xv * yu
    bad = det <= severe * np.median(det)
    if box is not None:
        vc = (np.arange(grid[0] - 1) + 0.5) / (grid[0] - 1)
        uc = (np.arange(grid[1] - 1) + 0.5) / (grid[1] - 1)
        in_text = ((vc[:, None] >= box[2]) & (vc[:, None] <= box[3]) & (uc[None] >= box[0]) & (uc[None] <= box[1]))
        bad |= (det <= 0) & in_text
    return int(bad.sum())


# --------------------------------------------------------------------- refine

def refine_lines(crop, ctrl, out_size, page=None, margins=False, iterations=None):
    """Network controls -> controls whose rows follow the lines of text.
    Returns the new controls and what was measured (pitch, points, shift)."""
    shrunk = Shrunk(crop, out_size, page)
    info = {"applied": False, "iterations": 0}
    start = ctrl
    good = (ctrl, 0)
    for it in range(ITERATIONS if iterations is None else iterations):
        mx, my, (pw, ph) = preview_map(ctrl, out_size, crop.shape)
        ink = shrunk.flatten(mx, my)
        pitch = line_pitch(ink)
        if pitch is None:
            info["reason"] = "no regular lines of text"
            break
        u, v, d, wt = line_shift_field(ink, pitch)
        if len(u) < MIN_POINTS:
            info["reason"] = f"only {len(u)} trusted measurements"
            break
        c = fit_field(u, v, d, wt)
        vv, uu = np.meshgrid(np.linspace(0, 1, 97), np.linspace(0, 1, 65), indexing="ij")
        box = text_box(ink, pitch, margin=0.0)
        # the lines only say how to move the text: away from it (a blank half page,
        # the margins) the correction fades out instead of being extrapolated
        taper = text_taper(uu, vv, box, TAPER_LINES * pitch / max(1, pw - 1), TAPER_LINES * pitch / max(1, ph - 1))
        dv_px = np.clip(field_grid(c, vv.shape), -0.5 * pitch, 0.5 * pitch) * taper
        du = np.zeros_like(dv_px)
        if margins:
            mf = margin_field(ink, pitch)
            if mf is not None:
                cl, cr, ul, ur = mf
                el = bspline.basis_ext(len(cl), vv.ravel()) @ cl
                er = bspline.basis_ext(len(cr), vv.ravel()) @ cr
                a = np.clip((uu.ravel() - ul) / (ur - ul), 0, 1)
                du = np.clip(((1 - a) * el + a * er).reshape(vv.shape), -0.5 * pitch, 0.5 * pitch) / max(1, pw - 1)
                du = du * taper
        ctrl = compose(ctrl, du, dv_px / max(1, ph - 1))
        # a round may fold a few cells that the next one straightens out: kept
        # only if, by then, the map folds no more than the network's did
        if map_folds(ctrl, box) <= map_folds(start, box):
            good = (ctrl, it + 1)
        mean_shift = float(np.average(np.abs(d), weights=wt) / pitch)
        # where the text is, for page_extent; measured before this round's small change
        info.update(applied=True, iterations=it + 1, pitch_px=pitch * out_size[0] / pw, points=int(len(u)),
                    mean_shift_lines=mean_shift, text_box=text_box(ink, pitch))
        if mean_shift < STOP_SHIFT:
            break   # already straight: another round would not change anything visible
    if info["applied"] and good[1] < info["iterations"]:
        info["reason"] = f"rounds after {good[1]} folded the map; kept round {good[1]}"
    info["kept_round"] = good[1]
    return good[0], info


# ---------------------------------------------------------------- page extent

def page_mask(crop, teacher, max_side=1000):
    """The sheet as the YOLO segmentation sees it: (mask uint8 0/255 at a
    reduced scale, scale = mask px per crop px), or None if it finds none."""
    try:
        contour = teacher.run_segmentation_yolo(crop, teacher.inferseg)
    except ValueError:
        return None
    s = min(1.0, max_side / max(crop.shape[:2]))
    size = (max(1, round(crop.shape[1] * s)), max(1, round(crop.shape[0] * s)))
    mask = np.zeros((size[1], size[0]), np.uint8)
    cv2.drawContours(mask, [np.round((contour.reshape(-1, 1, 2) + 0.5) * s - 0.5).astype(np.int32)], -1, 255, -1)
    return cv2.erode(mask, np.ones((5, 5), np.uint8)), s


def page_extent(ctrl, page, crop_shape, keep=None, step=0.01, coarse=2, tol_area=0.02, tol_side=0.25,
                max_out=0.5):
    """Parameters (u0, u1, v0, v1) of the output frame: of the rectangles of
    the parameter plane that hold the text block `keep` (or the middle of the
    network's frame, without text), the largest whose inside is at most
    `tol_area` off the sheet and none of whose sides is more than `tol_side`
    off it. Judged on the whole rectangle, so a corner of the sheet that bends
    away (the spine, a thumb) costs a little background at that corner, not
    a whole side of page, while a side lying along a strip of background is
    still refused. Inside `keep` the text counts as sheet.

    The map is evaluated once on a grid of parameters `step` apart; the sides
    are tried every `coarse` steps, all at once, with integral images."""
    mask, s = page
    h, w = crop_shape[:2]
    us = np.arange(-max_out, 1 + max_out + 0.5 * step, step)
    vs = np.arange(-max_out, 1 + max_out + 0.5 * step, step)
    m = bspline.evaluate_at(ctrl, vs, us)
    x = np.round((from_norm(m[0], 0, w) + 0.5) * s - 0.5).astype(int)
    y = np.round((from_norm(m[1], 0, h) + 0.5) * s - 0.5).astype(int)
    inside = (x >= 0) & (y >= 0) & (x < mask.shape[1]) & (y < mask.shape[0])
    on = np.zeros(x.shape, bool)
    on[inside] = mask[y[inside], x[inside]] > 0
    if keep is not None:
        # the text is on the sheet even where the mask says otherwise: lines run
        # into the curve of the spine, which the segmentation leaves out
        on[(vs[:, None] >= keep[2]) & (vs[:, None] <= keep[3]) & (us[None] >= keep[0]) & (us[None] <= keep[1])] = True
    off = (~on).astype(np.int64)

    S = np.zeros((off.shape[0] + 1, off.shape[1] + 1), np.int64)   # integral image
    S[1:, 1:] = off.cumsum(0).cumsum(1)
    R = np.zeros((off.shape[0], off.shape[1] + 1), np.int64)       # cumulative along rows
    R[:, 1:] = off.cumsum(1)
    C = np.zeros((off.shape[0] + 1, off.shape[1]), np.int64)       # cumulative along columns
    C[1:, :] = off.cumsum(0)

    k = keep if keep is not None else (0.3, 0.7, 0.3, 0.7)
    iu = lambda t: int(np.clip(np.round((t - us[0]) / step), 0, len(us) - 1))
    iv = lambda t: int(np.clip(np.round((t - vs[0]) / step), 0, len(vs) - 1))
    a0 = np.arange(0, iu(k[0]) + 1)[::-1][::coarse][::-1]           # left side: up to the text
    a1 = np.arange(iu(k[1]), len(us))[::coarse]
    b0 = np.arange(0, iv(k[2]) + 1)[::-1][::coarse][::-1]
    b1 = np.arange(iv(k[3]), len(vs))[::coarse]
    U0, U1, V0, V1 = np.meshgrid(a0, a1, b0, b1, indexing="ij", sparse=True)

    area = (U1 - U0 + 1) * (V1 - V0 + 1)
    inner_off = S[V1 + 1, U1 + 1] - S[V0, U1 + 1] - S[V1 + 1, U0] + S[V0, U0]
    n_u, n_v = (U1 - U0 + 1), (V1 - V0 + 1)
    top = (R[V0, U1 + 1] - R[V0, U0]) / n_u
    bottom = (R[V1, U1 + 1] - R[V1, U0]) / n_u
    left = (C[V1 + 1, U0] - C[V0, U0]) / n_v
    right = (C[V1 + 1, U1] - C[V0, U1]) / n_v
    ok = ((inner_off <= tol_area * area) & (top <= tol_side) & (bottom <= tol_side)
          & (left <= tol_side) & (right <= tol_side))
    if not ok.any():
        return (float(k[0]), float(k[1]), float(k[2]), float(k[3])) if keep is not None else (0.0, 1.0, 0.0, 1.0)
    score = np.where(ok, area, -1)
    i0, i1, j0, j1 = np.unravel_index(int(np.argmax(score)), score.shape)
    return float(us[a0[i0]]), float(us[a1[i1]]), float(vs[b0[j0]]), float(vs[b1[j1]])


def text_box(ink, pitch, margin=0.5):
    """The text block of a flat preview in parameters (u0, u1, v0, v1),
    from where 0.5% / 99.5% of the ink is, grown by `margin` line heights."""
    h, w = ink.shape
    tot = ink.sum()
    if tot <= 0:
        return None
    cu = np.cumsum(ink.sum(axis=0)) / tot
    cv = np.cumsum(ink.sum(axis=1)) / tot
    x0, x1 = np.searchsorted(cu, 0.005), np.searchsorted(cu, 0.995)
    y0, y1 = np.searchsorted(cv, 0.005), np.searchsorted(cv, 0.995)
    d = margin * pitch
    return ((x0 - d) / max(1, w - 1), (x1 + d) / max(1, w - 1), (y0 - d) / max(1, h - 1), (y1 + d) / max(1, h - 1))


# ------------------------------------------------------------------- metric

def line_residual(flat_rgb, page=None, width=PREVIEW_WIDTH):
    """How far the lines of a flat page are from straight: the mean, weighted
    by ink, of the height difference of each line between every strip and the
    reference strip, in line heights (0 = perfectly straight). None without
    regular text."""
    s = min(1.0, width / flat_rgb.shape[1])
    small = cv2.resize(flat_rgb, (max(1, round(flat_rgb.shape[1] * s)), max(1, round(flat_rgb.shape[0] * s))),
                       interpolation=cv2.INTER_AREA)
    ink = ink_mask(cv2.cvtColor(small, cv2.COLOR_RGB2GRAY), page)
    pitch = line_pitch(ink)
    if pitch is None:
        return None
    u, v, d, wt = line_shift_field(ink, pitch)
    if len(u) < MIN_POINTS:
        return None
    return float(np.average(np.abs(d), weights=wt) / pitch)
