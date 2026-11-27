"""HoraLab v2 — forensic detector for AI-generated images (NumPy/SciPy only).

Each signal is a pure function ``f(ctx) -> Signal`` that reads shared
precomputations (``Context``) and returns:
    value : raw measurement (in the unit used by the paper/methodology)
    score : evidence of AI in [0, 1]  (0 = real, 1 = AI, None = not applicable)

Optimizations ("coding challenge" style):
  * float32 everywhere; a central crop (no resampling, keeps the noise) bounds memory/time;
  * single precomputation per image (gray, noise residual, |FFT|², radius map);
  * O(N) radial profile with ``np.bincount`` and radius indices cached per shape (lru_cache);
  * per-patch/block statistics via ``reshape`` (zero-copy) instead of loops;
  * 8×8 DCT of every block with a single ``einsum`` (cached DCT matrix);
  * independent signals run in parallel (ThreadPool — NumPy/SciPy release the GIL);
    batches of images run in parallel with a ProcessPool.
"""
from __future__ import annotations

import os
import re
import time
from concurrent.futures import ProcessPoolExecutor, ThreadPoolExecutor
from dataclasses import dataclass, field
from functools import lru_cache
from pathlib import Path
from typing import Callable

import numpy as np
from PIL import Image, ImageOps
from scipy import fft as sfft

Image.MAX_IMAGE_PIXELS = 200_000_000
EPS = 1e-8
CROP = 1024           # max side of the analysed central crop
PATCH = 32            # patch size for D1/D2/D6/PRNU
CORNER = 256          # corner tiles (original frame) for chromatic aberration
FFT_WORKERS = -1      # scipy.fft threads; batch workers set 1 to avoid oversubscription


# Thresholds ("typically real" value, "typically AI" value) used by ramp().
# source: "pdf" = HoraLab v2 methodology table; "exp" = set in this experiment
# (the PDF gives no number for the exact measurement implemented here).
THRESHOLDS: dict[str, tuple[float, float, str]] = {
    "D1": (0.15, 0.02, "pdf"),       # R² of noise var ~ intensity
    "D2": (0.08, 0.15, "pdf"),       # excess |ACF|, lags 1-3
    "D3": (1.0, 0.7, "pdf"),         # mid/high band slope ratio
    "D4": (0.25, 0.40, "pdf"),       # correlation between octaves
    "D5": (1.0, 1.08, "pdf"),        # peak ratio at N/8 (4th root of power ratio)
    "D6_skew": (0.15, 0.03, "pdf"),  # noise |skew|
    "D6_cov": (0.10, 0.03, "exp"),   # CoV of noise level across channels
    "RGB": (0.85, 0.93, "pdf"),      # mean Pearson across channels
    "NOISE_RGB": (0.70, 0.92, "exp"),
    "DCT": (-2.0, -3.0, "exp"),      # log10(E_HF / E_LF)
    "BENFORD": (0.05, 0.10, "pdf"),  # KL(digits || Benford)
    "PRNU": (0.30, 0.15, "pdf"),     # CoV of per-block noise std
    "CA": (8.0, 3.0, "pdf"),         # radial shift (hundredths of a px)
    "DQT": (0.30, 0.15, "pdf"),      # CoV of the quantization table
}


def th(key: str) -> tuple[float, float]:
    return THRESHOLDS[key][:2]


# --------------------------------------------------------------------------- utilities
def ramp(v: float, real: float, ai: float) -> float:
    """Linearly maps ``v`` to [0,1]: ``real``→0, ``ai``→1 (works in both directions)."""
    if not np.isfinite(v):
        return 0.5
    return float(np.clip((v - real) / (ai - real), 0.0, 1.0))


def blocks(a: np.ndarray, p: int) -> np.ndarray:
    """(H,W) -> (nh, nw, p, p) without copying (view via reshape/swapaxes)."""
    h, w = (a.shape[0] // p) * p, (a.shape[1] // p) * p
    return a[:h, :w].reshape(h // p, p, w // p, p).swapaxes(1, 2)


def box3(a: np.ndarray) -> np.ndarray:
    """3×3 mean (reflect) over the last 2 axes via separable slice sums (no ndimage)."""
    p = np.pad(a, [(0, 0)] * (a.ndim - 2) + [(1, 1), (1, 1)], mode="reflect")
    s = p[..., :-2, :] + p[..., 1:-1, :] + p[..., 2:, :]
    return (s[..., :-2] + s[..., 1:-1] + s[..., 2:]) * np.float32(1 / 9)


def sobel_xy(a: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Separable Sobel (gx, gy) with slices; ~10x faster than ndimage on float32 arrays."""
    p = np.pad(a, 1, mode="edge")
    sy = p[:-2] + 2 * p[1:-1] + p[2:]               # smooth along y
    dy = p[2:] - p[:-2]                             # derivative along y
    return sy[:, 2:] - sy[:, :-2], dy[:, :-2] + 2 * dy[:, 1:-1] + dy[:, 2:]


@lru_cache(maxsize=8)
def radius_index(h: int, w: int) -> tuple[np.ndarray, np.ndarray]:
    """Integer radius of each bin of the centred spectrum and the count per radius (cached per shape)."""
    fy = np.fft.fftshift(np.fft.fftfreq(h)).astype(np.float32)[:, None] * h
    fx = np.fft.fftshift(np.fft.fftfreq(w)).astype(np.float32)[None, :] * w
    # normalise to the smaller side -> radius in "cycles per min(h,w)"
    s = min(h, w)
    r = np.sqrt((fy * s / h) ** 2 + (fx * s / w) ** 2)
    ri = np.rint(r).astype(np.int32).ravel()
    return ri, np.bincount(ri)


@lru_cache(maxsize=1)
def dct_matrix(n: int = 8) -> np.ndarray:
    k = np.arange(n)
    c = np.cos(np.pi * (2 * k[None, :] + 1) * k[:, None] / (2 * n)) * np.sqrt(2.0 / n)
    c[0] /= np.sqrt(2.0)
    return c.astype(np.float32)


@lru_cache(maxsize=4)
def residual_white_acf(size: int = 3, max_lag: int = 3) -> np.ndarray:
    """Theoretical ACF (lags 1..max_lag) that the residual filter x - box(x) induces on white noise.

    It is subtracted from the measured ACF, leaving only the "excess" correlation (convolution fingerprint).
    """
    h = -np.full((size, size), 1.0 / size**2)
    h[size // 2, size // 2] += 1.0
    pad = max_lag + size
    k = np.zeros((2 * pad + 1, 2 * pad + 1))
    k[pad - size // 2: pad + size // 2 + 1, pad - size // 2: pad + size // 2 + 1] = h
    ac = np.real(np.fft.ifft2(np.abs(np.fft.fft2(k)) ** 2))
    return (ac[0, 1: max_lag + 1] / ac[0, 0]).astype(np.float32)


# --------------------------------------------------------------------------- context
SMARTPHONE_MAKES = ("apple", "samsung", "google", "xiaomi", "huawei", "oneplus", "oppo",
                    "vivo", "motorola", "realme", "honor", "lg electronics", "sony mobile", "nothing")
AI_SOFTWARE_KEYS = ("stable diffusion", "comfyui", "automatic1111", "midjourney", "dall", "openai",
                    "firefly", "novelai", "invokeai", "fooocus", "flux", "leonardo", "diffusers",
                    "imagen", "gemini", "ideogram", "runway", "dreamstudio", "bing image creator",
                    "copilot")
IPTC_AI_SOURCE = ("trainedalgorithmicmedia", "compositesynthetic", "c2pa")
AI_PNG_KEYS = ("parameters", "prompt", "workflow", "negative_prompt", "sd-metadata", "dream",
               "invokeai_metadata", "c2pa")


@dataclass
class Meta:
    fmt: str = ""
    make: str = ""
    model: str = ""
    software: str = ""
    has_datetime_original: bool = False
    exposure_tags: int = 0
    ai_markers: list[str] = field(default_factory=list)
    qtables: list[np.ndarray] = field(default_factory=list)

    @property
    def is_smartphone(self) -> bool:
        mk, md = self.make.lower(), self.model.lower()
        return any(m in mk for m in SMARTPHONE_MAKES) or any(
            t in md for t in ("iphone", "pixel", "sm-", "galaxy", "redmi", "mi "))


def read_meta(img: Image.Image) -> Meta:
    m = Meta(fmt=(img.format or "").upper())
    try:
        ex = img.getexif()
        m.make = str(ex.get(0x010F, "")).strip("\x00 ").strip()
        m.model = str(ex.get(0x0110, "")).strip("\x00 ").strip()
        m.software = str(ex.get(0x0131, "")).strip("\x00 ").strip()
        sub = ex.get_ifd(0x8769)
        m.has_datetime_original = 0x9003 in sub
        m.exposure_tags = sum(t in sub for t in (0x829A, 0x829D, 0x8827, 0x920A))  # exp, f, ISO, focal
    except Exception:  # corrupted EXIF must not break the analysis
        pass
    # free text only from Software + PNG chunks (binary XMP/ICC/EXIF cause false positives)
    skip = {"xmp", "icc_profile", "exif", "photoshop", "adobe", "adobe_transform", "dpi"}
    chunks = {str(k).lower(): (v.decode("latin-1", "ignore") if isinstance(v, bytes) else str(v))
              for k, v in (img.info or {}).items() if str(k).lower() not in skip}
    text = " ".join([m.software, *chunks.values()]).lower()
    markers = {k for k in AI_SOFTWARE_KEYS if re.search(rf"\b{re.escape(k)}\b", text)}
    markers |= {k for k in AI_PNG_KEYS if k in chunks}
    xmp = img.info.get("xmp", b"") or b""
    xmp = (xmp.decode("utf-8", "ignore") if isinstance(xmp, bytes) else str(xmp)).lower()
    markers |= {k for k in IPTC_AI_SOURCE if k in xmp}   # official IPTC DigitalSourceType
    m.ai_markers = sorted(markers)
    q = getattr(img, "quantization", None)
    if q:
        m.qtables = [np.asarray(v, dtype=np.float32) for _, v in sorted(q.items())]
    return m


@dataclass
class Context:
    """Shared precomputations (done ONCE per image, before going parallel)."""
    path: str
    meta: Meta
    rgb: np.ndarray            # (3,H,W) float32 [0,255] — planar: contiguous channels
    gray: np.ndarray           # (H,W)   float32
    noise: np.ndarray          # (3,H,W) residual x - box3(x) per channel
    noise_gray: np.ndarray     # (H,W)
    power: np.ndarray          # centred |FFT(gray·hann)|², float32
    radial: np.ndarray         # mean radial log-power profile
    flat_mask: np.ndarray      # (nh,nw) "flat" patches (little texture)
    dct: np.ndarray            # (n_blocks, 8, 8) luminance DCT coefficients
    orig_size: tuple[int, int]  # (w, h) of the file
    corners: np.ndarray        # (4,3,k,k) corners of the original frame
    corner_origins: np.ndarray # (4,2) top-left (y,x) of each tile


def load_image(path: str | Path, crop: int = CROP, corner: int = CORNER):
    """Central ``crop``² crop (no resampling: keeps noise/periodicities) + 4 ``corner``² tiles
    from the corners of the ORIGINAL frame (where lateral chromatic aberration peaks)."""
    with Image.open(path) as im:
        meta = read_meta(im)
        im = ImageOps.exif_transpose(im) if meta.make else im
        im = im.convert("RGB")
        w, h = im.size
        cw, ch = min(w, crop), min(h, crop)
        l, t = (w - cw) // 2, (h - ch) // 2
        arr = np.asarray(im.crop((l, t, l + cw, t + ch)), dtype=np.float32)
        k = min(corner, w // 2, h // 2)
        boxes = [(0, 0), (w - k, 0), (0, h - k), (w - k, h - k)]
        corners = np.stack([np.asarray(im.crop((x, y, x + k, y + k)), dtype=np.float32)
                            for x, y in boxes]).transpose(0, 3, 1, 2).copy()   # (4,3,k,k)
        origins = np.array([(y, x) for x, y in boxes], dtype=np.float32)
    return arr, meta, (w, h), corners, origins


def build_context(path: str | Path, crop: int = CROP) -> Context:
    rgb, meta, size, corners, corner_origins = load_image(path, crop)
    h, w = rgb.shape[:2]
    h8, w8 = h - h % 8, w - w % 8          # multiple of 8 (DCT blocks/patches)
    rgb = np.ascontiguousarray(np.moveaxis(rgb[:h8, :w8], 2, 0))   # (3,H,W)
    lw = (np.float32(0.299), np.float32(0.587), np.float32(0.114))
    gray = lw[0] * rgb[0] + lw[1] * rgb[1] + lw[2] * rgb[2]
    noise = rgb - box3(rgb)
    noise_gray = lw[0] * noise[0] + lw[1] * noise[1] + lw[2] * noise[2]

    win = (np.hanning(h8).astype(np.float32)[:, None] * np.hanning(w8).astype(np.float32)[None, :])
    spec = sfft.fftshift(sfft.fft2((gray - gray.mean()) * win, workers=FFT_WORKERS))
    power = (spec.real ** 2 + spec.imag ** 2).astype(np.float32)
    del spec
    ri, cnt = radius_index(h8, w8)
    radial = np.bincount(ri, weights=np.log(power.ravel() + EPS)) / np.maximum(cnt, 1)

    # flat patches: residual variance below the median and no clipping
    nb = blocks(noise_gray, PATCH)
    gb = blocks(gray, PATCH)
    nvar = nb.var(axis=(2, 3))
    gmean = gb.mean(axis=(2, 3))
    ok = (gmean > 8) & (gmean < 247)
    thr = np.median(nvar[ok]) if ok.any() else np.inf
    flat = ok & (nvar <= thr) & (nvar > 1e-4)
    d = dct_matrix(8)
    coef = np.einsum("ij,njk,lk->nil", d, blocks(gray - 128.0, 8).reshape(-1, 8, 8), d,
                     optimize=True)
    return Context(str(path), meta, rgb, gray, noise, noise_gray, power,
                   radial.astype(np.float32), flat, coef, size, corners, corner_origins)


# --------------------------------------------------------------------------- signals
@dataclass
class Signal:
    name: str
    value: float
    score: float | None
    detail: dict = field(default_factory=dict)


def d1_heteroscedasticity(c: Context, n_bins: int = 12, q: float = 10) -> Signal:
    """D1: real => noise variance depends on intensity (Poisson/shot noise; AI => homogeneous noise).

    Estimates the noise level function (NLF) from the lower envelope: in each intensity
    bin, the ``q``-th percentile of the per-patch residual variance (rejects texture).
    Value = R² of the linear regression NLF ~ intensity.
    """
    nb, gb = blocks(c.noise_gray, PATCH // 2), blocks(c.gray, PATCH // 2)
    x, y = gb.mean(axis=(2, 3)).ravel(), nb.var(axis=(2, 3)).ravel()
    ok = (x > 8) & (x < 247) & (y > 1e-4)
    x, y = x[ok], y[ok]
    if x.size < 4 * n_bins or np.ptp(x) < 20:
        return Signal("D1_heteroscedasticity", np.nan, None, {"n": int(x.size)})
    edges = np.unique(np.percentile(x, np.linspace(0, 100, n_bins + 1)))
    idx = np.clip(np.searchsorted(edges, x, side="right") - 1, 0, len(edges) - 2)
    order = np.argsort(idx, kind="stable")          # group by bin in O(n log n), no per-pixel loop
    splits = np.flatnonzero(np.diff(idx[order])) + 1
    bx, by = [], []
    for g in np.split(order, splits):
        if g.size >= 8:
            bx.append(np.median(x[g]))
            by.append(np.percentile(y[g], q))
    bx, by = np.asarray(bx), np.asarray(by)
    if bx.size < 4:
        return Signal("D1_heteroscedasticity", np.nan, None, {"n": int(x.size)})
    slope, icpt = np.polyfit(bx, by, 1)
    r = np.corrcoef(bx, by)[0, 1]
    # slope sign is irrelevant: in sRGB the gamma makes a camera NLF DECREASE
    r2 = float(r * r) if np.isfinite(r) else 0.0
    return Signal("D1_heteroscedasticity", r2, ramp(r2, *th("D1")),
                  {"slope": float(slope), "intercept": float(icpt), "nlf_x": bx.tolist(),
                   "nlf_y": by.tolist(), "n": int(x.size)})


def d2_noise_autocorrelation(c: Context, max_lag: int = 3) -> Signal:
    """D2: noise autocorrelation (lags 1..3, H and V) in excess of what the filter explains."""
    nb = blocks(c.noise_gray, PATCH)[c.flat_mask]
    if nb.shape[0] < 4:
        nb = blocks(c.noise_gray, PATCH).reshape(-1, PATCH, PATCH)
    nb = nb - nb.mean(axis=(1, 2), keepdims=True)
    e0 = (nb * nb).sum() + EPS
    acf_h = np.array([(nb[:, :, :-k] * nb[:, :, k:]).sum() / e0 * PATCH / (PATCH - k)
                      for k in range(1, max_lag + 1)], dtype=np.float32)
    acf_v = np.array([(nb[:, :-k, :] * nb[:, k:, :]).sum() / e0 * PATCH / (PATCH - k)
                      for k in range(1, max_lag + 1)], dtype=np.float32)
    base = residual_white_acf(3, max_lag)
    excess = 0.5 * (np.abs(acf_h - base) + np.abs(acf_v - base))
    v = float(excess.mean())
    return Signal("D2_noise_autocorrelation", v, ramp(v, *th("D2")),
                  {"acf_h": acf_h.tolist(), "acf_v": acf_v.tolist(), "baseline": base.tolist()})


def _bands(c: Context, n_bands: int = 8):
    r = c.radial
    rmax = len(r) // 1.42  # ~on-axis Nyquist (drops the corners)
    edges = np.unique(np.geomspace(2, rmax, n_bands + 1).astype(int))
    return r, edges


def d3_spectral_hierarchy(c: Context) -> Signal:
    """D3 (Dieleman 2024): log-log decay per band; mid/high slope ratio."""
    r, edges = _bands(c)
    slopes = []
    for a, b in zip(edges[:-1], edges[1:]):
        f = np.arange(a, b + 1)
        slopes.append(np.polyfit(np.log(f), r[a:b + 1] / 2.0, 1)[0] if b - a >= 2 else np.nan)
    slopes = np.asarray(slopes, dtype=np.float32)
    k = len(slopes)
    mid = np.nanmean(slopes[k // 3: 2 * k // 3])
    high = np.nanmean(slopes[2 * k // 3:])
    # AI: abrupt HF drop -> |high| >> |mid| -> ratio < 0.7
    ratio = float(mid / min(high, -1e-3)) if mid < 0 else 2.0
    ratio = float(np.clip(ratio, 0.0, 3.0))
    return Signal("D3_spectral_hierarchy", ratio, ramp(ratio, *th("D3")),
                  {"slopes": slopes.tolist(), "edges": edges.tolist()})


def d4_fractal_selfsimilarity(c: Context, pts: int = 24) -> Signal:
    """D4: correlation between consecutive octaves of the (detrended) spectral profile."""
    r = c.radial
    nyq = int(len(r) / 1.42)
    octs = [(a, 2 * a) for a in (4, 8, 16, 32, 64, 128, 256) if 2 * a <= nyq]
    shapes = []
    for a, b in octs:
        f = np.arange(a, b + 1)
        seg = r[a:b + 1]
        lf = np.log(f)
        seg = seg - np.polyval(np.polyfit(lf, seg, 1), lf)    # remove the local power law
        shapes.append(np.interp(np.linspace(lf[0], lf[-1], pts), lf, seg))
    cors = [float(np.corrcoef(x, y)[0, 1]) for x, y in zip(shapes[:-1], shapes[1:])
            if x.std() > EPS and y.std() > EPS]
    v = float(np.mean(cors)) if cors else np.nan
    return Signal("D4_fractal_selfsimilarity", v, ramp(v, *th("D4")) if cors else None,
                  {"octaves": octs, "corrs": cors})


def d5_vae_periodicity(c: Context) -> Signal:
    """D5: excess energy at multiples of N/8 (8-px VAE grid) vs. the neighbourhood."""
    p = c.power
    h, w = p.shape
    cy, cx = h // 2, w // 2
    lp = np.log(p + EPS)
    ratios = []
    for ky in range(-4, 5):
        for kx in range(-4, 5):
            if ky == 0 and kx == 0:
                continue
            y, x = cy + ky * h // 8, cx + kx * w // 8
            if not (3 <= y < h - 3 and 3 <= x < w - 3):
                continue
            pk = lp[y - 1:y + 2, x - 1:x + 2].max()
            ring = lp[y - 3:y + 4, x - 3:x + 4].copy()
            ring[2:5, 2:5] = np.nan
            ratios.append(np.exp(pk - np.nanmedian(ring)))   # power ratio
    ratios = np.asarray(ratios, dtype=np.float32)
    # compressive mapping: ratio ~1 without a peak; 10x+ power peaks saturate
    v = float(np.median(ratios) ** 0.25) if ratios.size else np.nan
    # in JPEG the 8×8 block grid creates peaks exactly at N/8: confounded signal
    jpeg = bool(c.meta.qtables)
    score = None if (jpeg or not ratios.size) else ramp(v, *th("D5"))
    return Signal("D5_VAE_periodicity", v, score,
                  {"peak_power_ratios": ratios.tolist(), "jpeg_confounded": jpeg})


def _skew_kurt(x: np.ndarray) -> tuple[float, float]:
    x = x.astype(np.float64) - x.mean()      # 3rd/4th-order moments need float64
    x2 = x * x
    m2 = float(x2.mean()) + EPS
    return float((x2 * x).mean() / m2 ** 1.5), float((x2 * x2).mean() / m2 ** 2 - 3.0)


def d6_noise_distribution(c: Context) -> Signal:
    """D6: per-channel noise skew/kurtosis + (non-)uniformity of noise level across channels."""
    m = c.flat_mask
    stats, stds = [], []
    for ch in range(3):
        nb = blocks(c.noise[ch], PATCH)[m]
        if nb.size == 0:
            nb = c.noise[ch]
        x = nb.ravel()
        stats.append(_skew_kurt(x))
        stds.append(float(x.std()))
    skew = float(np.mean([abs(s) for s, _ in stats]))
    kurt = float(np.mean([k for _, k in stats]))
    stds_a = np.asarray(stds)
    cov_ch = float(stds_a.std() / (stds_a.mean() + EPS))
    score = 0.5 * ramp(skew, *th("D6_skew")) + 0.5 * ramp(cov_ch, *th("D6_cov"))
    return Signal("D6_noise_distribution", skew, score,
                  {"skew_kurt_rgb": stats, "std_rgb": stds, "channel_cov": cov_ch, "kurt": kurt})


def rgb_correlation(c: Context) -> Signal:
    """Mean Pearson correlation between the R, G, B channels."""
    x = c.rgb.reshape(3, -1)[:, ::3]        # subsample: 2nd-order statistic is stable
    cm = np.corrcoef(x)
    v = float(np.nanmean(cm[np.triu_indices(3, 1)]))
    return Signal("RGB_correlation", v, ramp(v, *th("RGB")), {"matrix": cm.tolist()})


def noise_interchannel(c: Context) -> Signal:
    """Correlation between the (high-pass) noise of R, G, B in flat regions."""
    m = c.flat_mask
    cols = [blocks(c.noise[ch], PATCH)[m].ravel() for ch in range(3)]
    if cols[0].size < 100:
        cols = [c.noise[ch].ravel() for ch in range(3)]
    cm = np.corrcoef(np.stack(cols))
    v = float(np.nanmean(cm[np.triu_indices(3, 1)]))
    return Signal("noise_interchannel_corr", v, ramp(v, *th("NOISE_RGB")), {"matrix": cm.tolist()})


def dct_hf_ratio(c: Context) -> Signal:
    """8×8 DCT energy: high (u+v≥8) / low (1≤u+v≤3). AI: 'smooth' spectrum, low ratio."""
    coef = c.dct
    u = np.add.outer(np.arange(8), np.arange(8))
    e = (coef * coef).mean(axis=0)
    v = float(np.log10(e[u >= 8].sum() / (e[(u >= 1) & (u <= 3)].sum() + EPS) + EPS))
    return Signal("DCT_HF_LF_ratio", v, ramp(v, *th("DCT")), {"energy_8x8": e.tolist()})


BENFORD = np.log10(1 + 1 / np.arange(1, 10)).astype(np.float32)


def benford(c: Context) -> Signal:
    """Benford's law on the first digit of the AC DCT coefficients (KL divergence)."""
    coef = c.dct
    a = np.abs(coef[:, 1:, :].ravel())
    a = a[a >= 1.0]
    if a.size < 1000:
        return Signal("Benford_DCT", np.nan, None)
    d = (a / 10.0 ** np.floor(np.log10(a))).astype(np.int8)   # first digit without strings
    p = np.bincount(d, minlength=10)[1:10].astype(np.float32)
    p /= p.sum()
    kl = float(np.sum(p * np.log((p + EPS) / BENFORD)))
    return Signal("Benford_DCT", kl, ramp(kl, *th("BENFORD")), {"digits": p.tolist()})


def prnu_lite(c: Context) -> Signal:
    """PRNU-lite: spatial variation of noise level (CoV of per-block std in flat areas)."""
    nb = blocks(c.noise_gray, PATCH)
    sd = nb.std(axis=(2, 3))[c.flat_mask]
    if sd.size < 8:
        return Signal("PRNU_lite", np.nan, None)
    v = float(sd.std() / (sd.mean() + EPS))
    return Signal("PRNU_lite", v, ramp(v, *th("PRNU")), {"n": int(sd.size)})


def _subpixel_shift(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """Sub-pixel shift (dy,dx) of b relative to a, for N tiles at once (batched FFT)."""
    a = a - a.mean(axis=(1, 2), keepdims=True)
    b = b - b.mean(axis=(1, 2), keepdims=True)
    fa, fb = sfft.rfft2(a, workers=FFT_WORKERS), sfft.rfft2(b, workers=FFT_WORKERS)
    cross = fb * np.conj(fa)
    xc = sfft.irfft2(cross / (np.abs(cross) + EPS), s=a.shape[1:], workers=FFT_WORKERS)
    n, h, w = xc.shape
    idx = xc.reshape(n, -1).argmax(axis=1)
    py, px = np.divmod(idx, w)
    ar = np.arange(n)

    def parab(m, p, c):   # vertex of the 3-point parabola (circular wrap)
        den = m - 2 * c + p
        return np.divide(0.5 * (m - p), den, out=np.zeros_like(den), where=np.abs(den) > EPS)

    c0 = xc[ar, py, px]
    dy = parab(xc[ar, (py - 1) % h, px], xc[ar, (py + 1) % h, px], c0)
    dx = parab(xc[ar, py, (px - 1) % w], xc[ar, py, (px + 1) % w], c0)
    sy = ((py + h // 2) % h - h // 2) + dy
    sx = ((px + w // 2) % w - w // 2) + dx
    return np.stack([sy, sx], axis=1)


def chromatic_aberration(c: Context, sub: int = 128) -> Signal:
    """Lateral chromatic aberration: sub-pixel shift of the R and B edges relative to G.

    Measured on the 4 corners of the ORIGINAL frame (lateral CA grows with the radius). Each
    corner is split into sub-tiles; in each one the shift comes from phase correlation of the
    gradients (Sobel, batched FFT) projected on the radial direction. Value = median
    |radial shift| over sub-tiles with edges, in hundredths of a pixel.
    """
    k = c.corners.shape[-1]
    sub = min(sub, k)
    W, H = c.orig_size
    grads, centers = [[], [], []], []
    for tile, (oy, ox) in zip(c.corners, c.corner_origins):
        for ch in range(3):
            gx, gy = sobel_xy(tile[ch])
            grads[ch].append(blocks(np.sqrt(gx * gx + gy * gy), sub).reshape(-1, sub, sub))
        n = k // sub
        ty, tx = np.divmod(np.arange(n * n), n)
        centers.append(np.stack([oy + (ty + .5) * sub - H / 2, ox + (tx + .5) * sub - W / 2], 1))
    grads = [np.concatenate(g) for g in grads]
    centers = np.concatenate(centers)
    energy = grads[1].mean(axis=(1, 2))
    sel = energy > max(np.median(energy) * 0.5, 1.0)
    if sel.sum() < 3:
        return Signal("chromatic_aberration", np.nan, None, {"tiles": int(sel.sum())})
    ur = centers[sel] / (np.linalg.norm(centers[sel], axis=1, keepdims=True) + EPS)
    res = {}
    for name, ch in (("caRG", 0), ("caBG", 2)):
        s = _subpixel_shift(grads[1][sel], grads[ch][sel])
        s = np.where(np.abs(s) > 3, np.nan, s)        # spurious peak (tile without structure)
        radial = np.abs((s * ur).sum(axis=1))
        res[name] = float(100 * np.nanmedian(radial)) if np.isfinite(radial).any() else np.nan
    vals = [x for x in res.values() if np.isfinite(x)]
    v = float(max(vals)) if vals else np.nan
    return Signal("chromatic_aberration", v, ramp(v, *th("CA")) if np.isfinite(v) else None,
                  {**res, "tiles": int(sel.sum())})


def exif_signal(c: Context) -> Signal:
    m = c.meta
    if m.ai_markers:
        return Signal("EXIF_metadata", 1.0, 1.0, {"ai_markers": m.ai_markers, "software": m.software})
    if m.make and m.model and (m.has_datetime_original or m.exposure_tags >= 2):
        return Signal("EXIF_metadata", 0.0, 0.05,
                      {"make": m.make, "model": m.model, "exposure_tags": m.exposure_tags})
    if m.make or m.model:
        return Signal("EXIF_metadata", 0.3, 0.3, {"make": m.make, "model": m.model})
    # missing EXIF is weak evidence (social networks strip metadata)
    return Signal("EXIF_metadata", 0.6, 0.6, {"fmt": m.fmt})


def jpeg_qtable(c: Context) -> Signal:
    """CoV of the luma quantization table. Cameras: varied tables; generators: q≈100/flat."""
    if not c.meta.qtables:
        return Signal("JPEG_DQT", np.nan, None, {"fmt": c.meta.fmt})
    q = c.meta.qtables[0]
    v = float(q.std() / (q.mean() + EPS))
    return Signal("JPEG_DQT", v, ramp(v, *th("DQT")), {"q_mean": float(q.mean())})


# --------------------------------------------------------------------------- verdict
SIGNALS: dict[str, tuple[Callable[[Context], Signal], str, float]] = {
    # name: (function, group, base weight)
    "D1": (d1_heteroscedasticity, "diffusion", 1.0),
    "D2": (d2_noise_autocorrelation, "diffusion", 1.0),
    "D3": (d3_spectral_hierarchy, "diffusion", 1.0),
    "D4": (d4_fractal_selfsimilarity, "diffusion", 1.0),
    "D5": (d5_vae_periodicity, "diffusion", 1.0),
    "D6": (d6_noise_distribution, "diffusion", 1.0),
    "RGB": (rgb_correlation, "pixel", 0.5),
    "NOISE_RGB": (noise_interchannel, "pixel", 0.7),
    "DCT": (dct_hf_ratio, "pixel", 0.6),
    "BENFORD": (benford, "pixel", 0.7),
    "PRNU": (prnu_lite, "pixel", 0.8),
    "CA": (chromatic_aberration, "pixel", 0.7),
    "EXIF": (exif_signal, "metadata", 1.5),
    "DQT": (jpeg_qtable, "metadata", 0.8),
}


def weights_for(meta: Meta, use_metadata: bool = True) -> dict[str, float]:
    """Calibrated weights: smartphone => computational photography mimics AI in D1/D2/D6."""
    w = {k: v[2] for k, v in SIGNALS.items()}
    if meta.is_smartphone:
        for k in ("D1", "D2", "D6"):
            w[k] *= 0.4
        for k in ("D3", "D4", "D5"):
            w[k] *= 1.3
        for k in ("EXIF", "DQT"):
            w[k] *= 1.5
    if meta.ai_markers:
        w["EXIF"] = 10.0         # an explicit generator signature is practically conclusive
    if not use_metadata:
        w["EXIF"] = w["DQT"] = 0.0
    return w


@dataclass
class Result:
    path: str
    verdict: str
    score: float
    confidence: float
    signals: dict[str, Signal]
    weights: dict[str, float]
    timings: dict[str, float]
    smartphone: bool
    calibrated: bool = False

    def row(self) -> dict:
        d = {"path": self.path, "verdict": self.verdict, "score": self.score,
             "confidence": self.confidence, "smartphone": self.smartphone}
        for k, s in self.signals.items():
            d[f"{k}_value"] = s.value
            d[f"{k}_score"] = s.score
        d["time_total_ms"] = self.timings.get("total", np.nan) * 1e3
        return d


def combine(signals: dict[str, Signal], weights: dict[str, float],
            lo: float = 0.42, hi: float = 0.58) -> tuple[str, float, float]:
    """Weighted mean of the applicable scores + an 'Inconclusive' band."""
    num = den = 0.0
    for k, s in signals.items():
        if s.score is None or weights.get(k, 0) <= 0:
            continue
        num += weights[k] * s.score
        den += weights[k]
    score = num / den if den else 0.5
    verdict = "AI" if score >= hi else "Real" if score <= lo else "Inconclusive"
    confidence = min(1.0, abs(score - 0.5) * 2)
    return verdict, float(score), float(confidence)


FEATURES = [*SIGNALS, "D6_cov"]


def feature_vector(r: Result) -> np.ndarray:
    """Raw signal values (NaN = not applicable) for the calibrator."""
    v = [r.signals[k].value for k in SIGNALS]
    v.append(r.signals["D6"].detail.get("channel_cov", np.nan))
    return np.asarray(v, dtype=np.float64)


class Calibrator:
    """L2 logistic regression in pure NumPy (Newton/IRLS) on the raw signal values.

    Learns the weight AND direction of each signal from labelled examples; replaces the fixed
    verdict thresholds when passed to ``analyze(..., calibrator=cal)``.
    """

    def __init__(self, features: list[str] | None = None, l2: float = 1.0):
        self.features = list(features or FEATURES)
        self.l2 = l2
        self.idx = [FEATURES.index(f) for f in self.features]

    def _prep(self, X: np.ndarray) -> np.ndarray:
        X = np.asarray(X, dtype=np.float64)[:, self.idx]
        X = np.where(np.isfinite(X), X, self.med_)
        return np.c_[np.ones(len(X)), (X - self.mu_) / self.sd_]

    def fit(self, X: np.ndarray, y: np.ndarray, iters: int = 50) -> "Calibrator":
        X = np.asarray(X, dtype=np.float64)[:, self.idx]
        self.med_ = np.nanmedian(X, axis=0)
        self.med_ = np.where(np.isfinite(self.med_), self.med_, 0.0)
        Xf = np.where(np.isfinite(X), X, self.med_)
        self.mu_, self.sd_ = Xf.mean(0), Xf.std(0) + 1e-9
        A = np.c_[np.ones(len(Xf)), (Xf - self.mu_) / self.sd_]
        y = np.asarray(y, dtype=np.float64)
        w = np.zeros(A.shape[1])
        reg = np.eye(A.shape[1]) * self.l2
        reg[0, 0] = 0.0                      # do not regularise the intercept
        for _ in range(iters):
            p = 1 / (1 + np.exp(-np.clip(A @ w, -30, 30)))
            g = A.T @ (p - y) + reg @ w
            Hs = (A * (p * (1 - p))[:, None]).T @ A + reg
            step = np.linalg.solve(Hs, g)
            w -= step
            if np.abs(step).max() < 1e-8:
                break
        self.w_ = w
        return self

    def predict_proba(self, X: np.ndarray) -> np.ndarray:
        return 1 / (1 + np.exp(-np.clip(self._prep(np.atleast_2d(X)) @ self.w_, -30, 30)))

    def coef(self) -> dict[str, float]:
        return dict(zip(self.features, self.w_[1:].tolist()))

    def save(self, path: str | Path) -> None:
        import json
        Path(path).write_text(json.dumps({"features": self.features, "l2": self.l2,
                                          **{k: getattr(self, k).tolist() for k in
                                             ("med_", "mu_", "sd_", "w_")}}, indent=1))

    @classmethod
    def load(cls, path: str | Path) -> "Calibrator":
        import json
        d = json.loads(Path(path).read_text())
        c = cls(d["features"], d["l2"])
        for k in ("med_", "mu_", "sd_", "w_"):
            setattr(c, k, np.asarray(d[k]))
        return c


def _run_one(name: str, ctx: Context) -> tuple[str, Signal, float]:
    t = time.perf_counter()
    fn = SIGNALS[name][0]
    try:
        s = fn(ctx)
    except Exception as e:  # a failing signal becomes "not applicable" instead of breaking the verdict
        s = Signal(fn.__name__, np.nan, None, {"error": repr(e)})
    return name, s, time.perf_counter() - t


def analyze(path: str | Path, parallel: bool = True, use_metadata: bool = True,
            max_workers: int | None = None, crop: int = CROP,
            thresholds: tuple[float, float] = (0.42, 0.58),
            calibrator: Calibrator | None = None) -> Result:
    t0 = time.perf_counter()
    ctx = build_context(path, crop)
    t_ctx = time.perf_counter() - t0
    names = list(SIGNALS)
    if parallel:
        with ThreadPoolExecutor(max_workers=max_workers or min(8, len(names))) as ex:
            out = list(ex.map(lambda n: _run_one(n, ctx), names))
    else:
        out = [_run_one(n, ctx) for n in names]
    sigs = {n: s for n, s, _ in out}
    timings = {n: dt for n, _, dt in out}
    timings["context"] = t_ctx
    w = weights_for(ctx.meta, use_metadata)
    verdict, score, conf = combine(sigs, w, *thresholds)
    res = Result(str(path), verdict, score, conf, sigs, w, timings, ctx.meta.is_smartphone)
    if calibrator is not None:
        res.score = float(calibrator.predict_proba(feature_vector(res))[0])
        if ctx.meta.ai_markers and use_metadata:   # a declared generator stays conclusive
            res.score = max(res.score, 0.99)
        lo, hi = thresholds
        res.verdict = "AI" if res.score >= hi else "Real" if res.score <= lo else "Inconclusive"
        res.confidence = min(1.0, abs(res.score - 0.5) * 2)
        res.calibrated = True
    timings["total"] = time.perf_counter() - t0
    return res


def _batch_worker(args) -> Result:
    global FFT_WORKERS
    FFT_WORKERS = 1                # one process per core already saturates the CPU
    path, use_metadata, crop = args
    return analyze(path, parallel=False, use_metadata=use_metadata, crop=crop)


def analyze_batch(paths: list[str | Path], workers: int | None = None,
                  use_metadata: bool = True, crop: int = CROP) -> list[Result]:
    """Parallelises ACROSS images (processes); within each image the signals run
    sequentially to avoid CPU oversubscription."""
    workers = workers or max(1, (os.cpu_count() or 2) - 1)
    os.environ.setdefault("OMP_NUM_THREADS", "1")
    jobs = [(str(p), use_metadata, crop) for p in paths]
    with ProcessPoolExecutor(max_workers=workers) as ex:
        return list(ex.map(_batch_worker, jobs, chunksize=1))


def explain(r: Result) -> str:
    lines = [f"{Path(r.path).name}: {r.verdict}  (AI score={r.score:.2f}, confidence={r.confidence:.2f}"
             f"{', smartphone' if r.smartphone else ''}"
             f"{', calibrator verdict' if r.calibrated else ', HoraLab v2 rules'})"]
    for k, s in r.signals.items():
        sc = "  n/a" if s.score is None else f"{s.score:5.2f}"
        lines.append(f"  {k:<10}{s.name:<32} value={s.value:>9.4f}  score={sc}  weight={r.weights[k]:.2f}")
    return "\n".join(lines)


if __name__ == "__main__":
    import sys
    for p in sys.argv[1:]:
        print(explain(analyze(p)))
