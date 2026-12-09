"""v1.6.42 (opt-in, off by default): per-depth NUCLEI contrast window for deep
stacks whose signal-to-noise ratio drops with depth.

The NUCLEI contrast window (Cont_min / Cont_max) is one pair for the whole
stack, set by the bright top slices; in deep, dim stacks the deep nuclei end
at 0-10 / 255 and no threshold finds them. With ``nuclei_depth_window`` the
window follows the depth profile of the NUCLEI channel (Cell 12, after the
median denoise and the haze removal), per Z slab of ``slab_um`` (centres
every half slab, interpolated along Z):

    bg(z) = median,  signal(z) = p99.9 - median,  noise(z) = MAD
    ratio(z) = (signal / noise)(z) / best slab's (signal / noise)
    s(z)  = strength * clip((snr_start - ratio(z)) / snr_ramp, 0, 1)
    Cont_min(z) = Cont_min + s(z) * (bg(z) - bg_stack)
    Cont_max(z) = Cont_min(z) + (Cont_max - Cont_min) * clip(signal(z) / signal_stack, 1 / max_gain, 1) ** s(z)

so slices whose SNR is still within ``snr_start`` of the best slab keep the
stock window. It is applied only when the stack passes the gate (Cell 8,
`depth_gate_features` on the original NUCLEI channel):

    depth >= min_depth_um  and  min_snr_bottom <= SNR of the deepest third <= max_snr_bottom

i.e. deep, dim at depth, but not so noisy that nothing can be recovered.

Evidence: on the GT9 ground truth completed at depth (deep nuclei added and
checked by eye) mean F1 +0.027 (true positives 184 -> 200, false positives
31 -> 35); mean F1 over nine 0.5235 -> 0.5265; the gate keeps the other
ground truths stock. GT9's completion is not independently confirmed (the
same completion of GT1 was dropped: a second annotation confirmed 4 of its
47 added nuclei). NOT validated
leave-one-image-out: GT9 is the only scored ground truth that switches on,
and the lower SNR limit was set after seeing that GT1 (SNR 4.3 at depth) is
not helped. Hence off by default.
"""

import numpy as np

DEFAULT_CONFIG = {
    "strength": 0.5, "snr_start": 0.7, "snr_ramp": 0.2, "slab_um": 12.0, "max_gain": 4.0,
    "min_depth_um": 30.0, "min_snr_bottom": 5.8, "max_snr_bottom": 20.0,
    # side-view recovery of missed nuclei on the gated stacks (helpers/nuclei_side.py); 0 = off
    "recover_shape_snr": 1.5,
}


def depth_gate_features(nuclei_channel, voxel_z_um):
    """Stack depth (um) and absolute SNR of the deepest third of the original
    NUCLEI channel (Z, Y, X), on a 0-255 scale of the channel's own range."""
    ch = np.asarray(nuclei_channel)
    z_n = ch.shape[0]
    out = {"depth_um": round(z_n * float(voxel_z_um), 1), "snr_bottom": None}
    if z_n < 3:
        return out
    lo, hi = float(ch.min()), float(ch.max())
    idx = np.array_split(np.arange(z_n), 3)[-1]
    sub = ch[idx[0]:idx[-1] + 1]
    sub = sub[:, ::2, ::2] if sub.size > 4_000_000 else sub
    s = (sub.astype(np.float32).ravel() - lo) / max(hi - lo, 1e-9) * 255.0
    bg = float(np.median(s))
    noise = 1.4826 * float(np.median(np.abs(s - bg)))
    signal = max(float(np.percentile(s, 99.95)) - bg, 1e-6)
    out["snr_bottom"] = round(signal / max(noise, 1e-3), 2)
    return out


def depth_gate(feats, config=None):
    """(on, reason) of the gate for features from `depth_gate_features`."""
    c = {**DEFAULT_CONFIG, **(config or {})}
    d, s = feats.get("depth_um"), feats.get("snr_bottom")
    if s is None:
        return False, "single plane / too few slices"
    if d < c["min_depth_um"]:
        return False, f"stack {d:g} um < {c['min_depth_um']:g} um deep"
    if s > c["max_snr_bottom"]:
        return False, f"SNR at depth {s:g} > {c['max_snr_bottom']:g} (not dim at depth)"
    if s < c["min_snr_bottom"]:
        return False, f"SNR at depth {s:g} < {c['min_snr_bottom']:g} (too noisy to recover)"
    return True, f"stack {d:g} um deep, SNR at depth {s:g}"


def _level(a):
    a = a[::2, ::2] if a.ndim == 2 else a[:, ::2, ::2]
    bg = float(np.median(a))
    noise = max(1.4826 * float(np.median(np.abs(a - bg))), 1e-3)
    return bg, max(float(np.percentile(a, 99.9)) - bg, 1e-3), noise


def window_profile(img, cmin, cmax, r_z_um, config=None):
    """Per-slice (Z,) Cont_min, Cont_max of the (Z, Y, X) NUCLEI channel, and
    the profile dict (None when the window is the stock one)."""
    c = {**DEFAULT_CONFIG, **(config or {})}
    z_n = img.shape[0]
    if c["strength"] <= 0 or z_n < 3:
        return np.full(z_n, float(cmin)), np.full(z_n, float(cmax)), None
    bg_all, sig_all, _ = _level(img)
    half = max(1, int(round(c["slab_um"] / r_z_um / 2)))
    centres = np.unique(np.clip(np.arange(0, z_n + half, half), 0, z_n - 1)).tolist()
    lv = np.array([_level(img[max(0, k - half): k + half + 1]) for k in centres])
    z = np.arange(z_n)
    bg = np.interp(z, centres, lv[:, 0])
    sig = np.interp(z, centres, lv[:, 1])
    snr = lv[:, 1] / lv[:, 2]
    ratio = np.interp(z, centres, snr / np.max(snr))
    s_z = c["strength"] * np.clip((c["snr_start"] - ratio) / c["snr_ramp"], 0.0, 1.0)
    scale = np.clip(sig / sig_all, 1.0 / c["max_gain"], 1.0) ** s_z
    lo = cmin + s_z * (bg - bg_all)
    hi = lo + (cmax - cmin) * scale
    return lo, hi, {"snr_ratio": ratio, "strength_z": s_z}


def apply_window(img, lo, hi, gamma):
    """`napari_contrast_gamma_uint8` with one window per Z slice."""
    lo, hi = np.asarray(lo, np.float32), np.asarray(hi, np.float32)
    x = (img.astype(np.float32) - lo[:, None, None]) / np.maximum(hi - lo, 1e-6)[:, None, None]
    x = np.clip(x, 0.0, 1.0) ** float(gamma)
    return (x * 255).round().astype(np.uint8)
