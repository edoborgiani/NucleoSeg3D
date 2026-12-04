"""v1.6.42 (opt-in, off by default): nuclei cut by the image border, and
side-view recovery of missed nuclei in deep, dim stacks.

Truncation rule (``nuclei_drop_truncated``)
-------------------------------------------
A nucleus cut by the top / bottom of the stack or by an XY border of the
ROI counts only if more than half of it is inside. Nuclei are
near-spherical, so the size a whole nucleus would have is predicted from its
uncut directions:

    k    = median(Z length / XY diameter) of the nuclei that touch no border
           (axial blur elongation + segmentation habit, per image)
    d    = XY diameter: equivalent diameter of its largest XY section when
           X and Y are uncut; else the largest of its uncut X / Y extent and
           (if Z is uncut) Z length / k
    fraction inside, per cut direction = visible extent / expected extent
           (Z: k d; X, Y: d)    -> kept if every fraction >= 0.5

For a nucleus cut at its equator the uncut directions give the full
diameter, so the rule is unbiased at the 0.5 decision point. A direction cut
at both ends (image thinner than the nucleus) is not tested.

Side-view recovery (``nuclei_depth_window_config['recover_shape_snr']``,
only with the per-depth window, on the stacks its gate switches on)
-------------------------------------------------------------------------
In XZ / YZ a nucleus is an ellipse of known size (XY radius, Z radius = k x
it). The NUCLEI channel is mirrored at the top and bottom of the stack (a
nucleus cut by the stack end becomes whole again, its centre inside the
stack exactly when more than half of it is inside), filtered with an
ellipsoid-matched blob filter (difference of anisotropic Gaussians), and
its maxima where no nucleus was found are added when the filter response is
>= ``recover_shape_snr`` x the slice noise (works inside dense clusters,
whose own light raises the local background); each is grown from its seed
inside its ellipsoid over the voxels above background + 0.4 x its contrast.
"""

import numpy as np
from scipy import ndimage

MIN_REFERENCE = 5
K_FALLBACK = 1.3


def nucleus_table(labels, voxel_zyx):
    """Per label: which borders it touches and its extents (um)."""
    vz, vy, vx = (float(v) for v in voxel_zyx)
    shape = labels.shape
    rows = []
    for i, sl in enumerate(ndimage.find_objects(labels), 1):
        if sl is None:
            continue
        m = labels[sl] == i
        area = m.sum(axis=(1, 2))
        zs = np.nonzero(area)[0]
        rows.append((i, sl[0].start == 0, sl[0].stop == shape[0], sl[1].start == 0, sl[1].stop == shape[1],
                     sl[2].start == 0, sl[2].stop == shape[2], (zs[-1] - zs[0] + 1) * vz,
                     (sl[1].stop - sl[1].start) * vy, (sl[2].stop - sl[2].start) * vx,
                     2 * np.sqrt(area.max() * vy * vx / np.pi)))
    keys = ("id", "z0", "z1", "y0", "y1", "x0", "x1", "z_len", "y_len", "x_len", "d_area")
    if not rows:
        return {k: np.array([]) for k in keys}
    return {k: np.array(v) for k, v in zip(keys, zip(*rows))}


def truncation(labels, voxel_zyx, k=None):
    """Table of `nucleus_table` + 'fraction' (smallest, of the cut
    directions) and 'keep'; and the Z / XY elongation k used."""
    t = nucleus_table(labels, voxel_zyx)
    n = len(t["id"])
    cz, cy, cx = t["z0"] | t["z1"], t["y0"] | t["y1"], t["x0"] | t["x1"]
    if k is None:
        whole = ~(cz | cy | cx) & (t["z_len"] >= 3 * float(voxel_zyx[0])) if n else np.zeros(0, bool)
        k = float(np.median(t["z_len"][whole] / t["d_area"][whole])) if whole.sum() >= MIN_REFERENCE \
            else K_FALLBACK
    frac = np.ones(n)
    for j in range(n):
        tz = cz[j] and not (t["z0"][j] and t["z1"][j])
        ty = cy[j] and not (t["y0"][j] and t["y1"][j])
        tx = cx[j] and not (t["x0"][j] and t["x1"][j])
        if not (tz or ty or tx):
            continue
        if not (cy[j] or cx[j]):
            d = t["d_area"][j]
        else:
            cand = ([t["y_len"][j]] if not cy[j] else []) + ([t["x_len"][j]] if not cx[j] else []) \
                + ([t["z_len"][j] / k] if not cz[j] else [])
            if not cand:
                continue
            d = max(cand)
        f = []
        if tz:
            f.append(t["z_len"][j] / max(k * d, 1e-6))
        if ty:
            f.append(t["y_len"][j] / max(d, 1e-6))
        if tx:
            f.append(t["x_len"][j] / max(d, 1e-6))
        frac[j] = min(f)
    t["fraction"] = frac
    t["keep"] = frac >= 0.5
    return t, k


def drop_truncated(labels, voxel_zyx, k=None):
    """Labels without the nuclei less than half inside (relabelled 1..n);
    (labels, n removed, k)."""
    from skimage.segmentation import relabel_sequential
    t, k = truncation(labels, voxel_zyx, k)
    drop = t["id"][~t["keep"]]
    out = labels.copy()
    if drop.size:
        out[np.isin(labels, drop)] = 0
        out = relabel_sequential(out)[0]
    return out, int(drop.size), k


def nucleus_shape(labels, voxel_zyx):
    """(XY radius, Z radius, k) in um, from the image's own nuclei."""
    t, k = truncation(labels, voxel_zyx)
    whole = ~(t["z0"] | t["z1"] | t["y0"] | t["y1"] | t["x0"] | t["x1"])
    d = float(np.median(t["d_area"][whole] if whole.sum() >= MIN_REFERENCE else t["d_area"]))
    return d / 2, k * d / 2, k


def recover_by_shape(img, labels, voxel_zyx, min_snr=0.5, edge=0.4, criterion="shape", return_info=False):
    """Side-view recovery (module docstring). ``img``: the NUCLEI channel
    (Z, Y, X) on the grid of ``labels``. Returns the labels with the
    recovered nuclei added (ids after the existing ones)."""
    vz, vy, _ = (float(v) for v in voxel_zyx)
    if labels.max() == 0 or labels.shape[0] < 3:
        return (labels, [], {}) if return_info else labels
    r_xy, r_z, k = nucleus_shape(labels, voxel_zyx)
    rz_px, rxy_px = r_z / vz, r_xy / vy
    img = np.asarray(img, np.float32)
    pad = int(np.ceil(1.6 * rz_px))
    mir = np.pad(img, ((pad, pad), (0, 0), (0, 0)), mode="symmetric")
    dog = (ndimage.gaussian_filter(mir, (0.5 * rz_px, 0.5 * rxy_px, 0.5 * rxy_px))
           - ndimage.gaussian_filter(mir, (0.8 * rz_px, 0.8 * rxy_px, 0.8 * rxy_px)))[pad:pad + img.shape[0]]
    sm = ndimage.gaussian_filter(mir, (0.25 * rz_px, 0.25 * rxy_px, 0.25 * rxy_px))[pad:pad + img.shape[0]]
    del mir
    fp = (max(3, int(rz_px)) | 1, max(3, int(rxy_px)) | 1, max(3, int(rxy_px)) | 1)
    peaks = np.argwhere((dog == ndimage.maximum_filter(dog, size=fp)) & (dog > 0) & (labels == 0))
    noise = np.array([max(1.4826 * float(np.median(np.abs(s - np.median(s)))), 1e-6) for s in img[:, ::2, ::2]])
    out = labels.copy()
    nxt = int(labels.max()) + 1
    full_vol = 4 / 3 * np.pi * rxy_px ** 2 * rz_px
    bz, by = int(np.ceil(1.2 * rz_px)), int(np.ceil(1.2 * rxy_px))
    b_xy, b_z = 3 * int(np.ceil(rxy_px)), 3 * int(np.ceil(rz_px))
    info = []
    for idx in np.argsort(-dog[tuple(peaks.T)]) if len(peaks) else []:
        z, y, x = peaks[idx]
        if out[z, y, x]:
            continue
        box = img[max(0, z - b_z):z + b_z + 1, max(0, y - b_xy):y + b_xy + 1, max(0, x - b_xy):x + b_xy + 1]
        bg = float(np.percentile(box, 20))
        con = float(sm[z, y, x]) - bg
        test = float(dog[z, y, x]) if criterion == "shape" else con
        if test < min_snr * noise[z] or con <= 0:
            continue
        zs = slice(max(0, z - bz), min(img.shape[0], z + bz + 1))
        ys = slice(max(0, y - by), min(img.shape[1], y + by + 1))
        xs = slice(max(0, x - by), min(img.shape[2], x + by + 1))
        gz, gy, gx = np.ogrid[zs, ys, xs]
        ell = ((gz - z) / (1.2 * rz_px)) ** 2 + ((gy - y) / (1.2 * rxy_px)) ** 2 \
            + ((gx - x) / (1.2 * rxy_px)) ** 2 <= 1
        lab, _ = ndimage.label(ell & (sm[zs, ys, xs] > bg + edge * con) & (out[zs, ys, xs] == 0))
        seed = lab[z - zs.start, y - ys.start, x - xs.start]
        if not seed:
            continue
        reg = lab == seed
        if not 0.25 * full_vol <= reg.sum() <= 1.5 * full_vol:
            continue
        out[zs, ys, xs][reg] = nxt
        info.append({"id": nxt, "zyx": (int(z), int(y), int(x)), "contrast_snr": con / noise[z],
                     "shape_snr": float(dog[z, y, x]) / noise[z]})
        nxt += 1
    if return_info:
        return out, info, {"r_xy_um": r_xy, "r_z_um": r_z, "k": k}
    return out


def finish_nuclei_labels(labels, nuclei_img, voxel_zyx, side_recovery=None, drop_truncated_nuclei=False,
                         verbose=True):
    """Last step of `segment_nuclei` (v1.6.42, both opt-in): side-view
    recovery (``side_recovery`` = {"min_snr": ...} or None), then the
    truncation rule."""
    if labels.ndim != 3 or labels.shape[0] < 2:
        return labels
    if side_recovery:
        n0 = int(labels.max())
        labels = recover_by_shape(nuclei_img, labels, voxel_zyx, min_snr=float(side_recovery["min_snr"]))
        if verbose:
            print(f"Side-view recovery (nucleus-shaped spots, filter >= {side_recovery['min_snr']:g} x noise): "
                  f"+{int(labels.max()) - n0} nuclei")
    if drop_truncated_nuclei:
        n0 = len(np.unique(labels)) - 1
        labels, n_drop, k = drop_truncated(labels, voxel_zyx)
        if verbose:
            print(f"Nuclei cut by the image border with less than half inside removed "
                  f"(nuclei_drop_truncated, Z/XY elongation {k:.2f}): {n_drop} of {n0}")
    return labels
