"""Foreground-preserving background augmentation and bias diagnostics for RiceLens v3.

IMPORTANT:
  - Augmentation is strictly synthetic domain randomization, NOT genuine field evidence.
  - Background pools MUST be split disjointly across train / val / test partitions BEFORE
    compositing so no background texture ever leaks across splits.
  - Every transformation preserves pixel alignment between the RGB composite and the
    binary 0/255 foreground mask.
"""

from __future__ import annotations

import hashlib
from pathlib import Path

import cv2
import numpy as np


def _digest_array(arr: np.ndarray) -> str:
    return hashlib.sha256(str(arr.shape).encode() + arr.tobytes()).hexdigest()


def split_background_pool(
    bg_items: list,
    ratios: tuple[float, float, float] = (0.70, 0.15, 0.15),
    seed: int = 42,
) -> dict[str, list]:
    """Partition background images/paths into disjoint train/val/test pools.

    Verifies exact split ratios sum to 1.0 and rejects duplicate object identities
    (or duplicate SHA-256 digests when numpy arrays or Paths are supplied).
    """
    if abs(sum(ratios) - 1.0) > 1e-6 or any(r <= 0 for r in ratios):
        raise ValueError("ratios must be positive and sum to 1.0")
    if len(bg_items) < 3:
        raise ValueError("Background pool needs at least 3 distinct items to split cleanly.")

    # Deduplicate / detect leakage by content hash for arrays and Paths
    seen: set[str] = set()
    unique: list = []
    for item in bg_items:
        if isinstance(item, np.ndarray):
            key = _digest_array(item)
        elif isinstance(item, (str, Path)):
            p = Path(item)
            key = hashlib.sha256(p.read_bytes()).hexdigest() if p.is_file() else str(p.resolve())
        else:
            key = repr(item)
        if key not in seen:
            seen.add(key)
            unique.append(item)

    if len(unique) < 3:
        raise ValueError("Fewer than 3 unique background items after deduplication.")

    rng = np.random.default_rng(seed)
    order = rng.permutation(len(unique))
    n = len(unique)
    n_train = max(1, int(round(n * ratios[0])))
    n_val = max(1, int(round(n * ratios[1])))
    if n_train + n_val >= n:
        n_train = max(1, n - 2)
        n_val = 1

    train_idx = order[:n_train]
    val_idx = order[n_train : n_train + n_val]
    test_idx = order[n_train + n_val :]
    return {
        "train": [unique[i] for i in train_idx],
        "val": [unique[i] for i in val_idx],
        "test": [unique[i] for i in test_idx],
    }


def _random_crop_or_resize(bg: np.ndarray, size: int, rng: np.random.Generator) -> np.ndarray:
    """Randomly crop a background patch (or resize if smaller) to (size, size, 3)."""
    h, w = bg.shape[:2]
    if min(h, w) >= size:
        crop_side = int(rng.integers(size, min(h, w) + 1))
        y0 = int(rng.integers(0, h - crop_side + 1))
        x0 = int(rng.integers(0, w - crop_side + 1))
        patch = bg[y0 : y0 + crop_side, x0 : x0 + crop_side]
        return cv2.resize(patch, (size, size), interpolation=cv2.INTER_LINEAR)
    return cv2.resize(bg, (size, size), interpolation=cv2.INTER_LINEAR)


def _apply_lighting_and_shadow(img: np.ndarray, rng: np.random.Generator) -> np.ndarray:
    """Apply directional lighting gradient, soft cast shadow blob, color jitter, and camera noise."""
    out = img.astype(np.float32)
    h, w = out.shape[:2]

    # Global brightness & contrast jitter
    alpha = float(rng.uniform(0.75, 1.25))
    beta = float(rng.uniform(-22.0, 22.0))
    out = out * alpha + beta

    # White-balance / color temperature drift
    gains = rng.uniform(0.88, 1.12, size=(1, 1, 3)).astype(np.float32)
    out = out * gains

    # Linear illumination gradient (simulates window/overhead light falloff)
    if rng.random() < 0.8:
        yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
        angle = float(rng.uniform(0, 2 * np.pi))
        coord = (xx / max(1, w - 1) - 0.5) * np.cos(angle) + (yy / max(1, h - 1) - 0.5) * np.sin(angle)
        strength = float(rng.uniform(0.10, 0.35))
        grad = 1.0 + coord * strength * 2.0
        out = out * grad[..., None]

    # Soft elliptical shadow (simulates hand/phone shadow)
    if rng.random() < 0.55:
        shadow_mask = np.zeros((h, w), dtype=np.float32)
        cx = int(rng.integers(0, w))
        cy = int(rng.integers(0, h))
        ax = int(rng.integers(max(8, w // 6), max(12, w // 2)))
        ay = int(rng.integers(max(8, h // 6), max(12, h // 2)))
        ang = float(rng.uniform(0, 180))
        cv2.ellipse(shadow_mask, (cx, cy), (ax, ay), ang, 0, 360, 1.0, -1)
        k = max(15, (min(h, w) // 5) | 1)
        shadow_mask = cv2.GaussianBlur(shadow_mask, (k, k), 0)
        depth = float(rng.uniform(0.20, 0.50))
        out = out * (1.0 - depth * shadow_mask[..., None])

    # Mild sensor noise
    if rng.random() < 0.7:
        sigma = float(rng.uniform(2.0, 9.0))
        out = out + rng.normal(0.0, sigma, size=out.shape).astype(np.float32)

    return np.clip(out, 0, 255).astype(np.uint8)


def _synthetic_background(size: int, rng: np.random.Generator) -> np.ndarray:
    """Fallback solid/gradient/textured synthetic background when no external image is sampled."""
    base_color = rng.integers(15, 235, size=(1, 1, 3)).astype(np.float32)
    bg = np.broadcast_to(base_color, (size, size, 3)).copy()
    bg += rng.normal(0.0, float(rng.uniform(3.0, 18.0)), size=bg.shape).astype(np.float32)
    return np.clip(bg, 0, 255).astype(np.uint8)


def composite_foreground(
    fg_rgb: np.ndarray,
    fg_mask: np.ndarray,
    bg_rgb: np.ndarray | None,
    rng: np.random.Generator,
    *,
    output_size: int = 192,
    scale_range: tuple[float, float] = (0.55, 1.05),
    rotate_deg: float = 180.0,
    allow_flip: bool = True,
    feather_px: int = 3,
    blur_prob: float = 0.25,
    include_drop_shadow: bool = True,
) -> tuple[np.ndarray, np.ndarray]:
    """Composite a segmented foreground object onto a varied background.

    Preserves exact foreground identity and alignment with the returned binary 0/255 mask.
    When `fg_mask` is empty (non-rice), returns only the transformed background/scene with an
    all-zero mask.
    """
    if fg_rgb.ndim != 3 or fg_rgb.shape[2] != 3 or fg_mask.shape != fg_rgb.shape[:2]:
        raise ValueError("fg_rgb (H,W,3) and fg_mask (H,W) shapes must align.")
    binary_mask = (fg_mask > 0).astype(np.uint8) * 255

    if bg_rgb is None:
        canvas = _synthetic_background(output_size, rng)
    else:
        canvas = _random_crop_or_resize(bg_rgb, output_size, rng)
    # Randomize background orientation so textures never encode class orientation
    if rng.random() < 0.5:
        canvas = np.fliplr(canvas).copy()
    if rng.random() < 0.5:
        canvas = np.flipud(canvas).copy()

    if not binary_mask.any():
        out_img = _apply_lighting_and_shadow(canvas, rng)
        return out_img, np.zeros((output_size, output_size), dtype=np.uint8)

    # Extract tight foreground crop to preserve aspect ratio under scale/placement
    ys, xs = np.nonzero(binary_mask)
    y0, y1 = int(ys.min()), int(ys.max()) + 1
    x0, x1 = int(xs.min()), int(xs.max()) + 1
    fg_crop = fg_rgb[y0:y1, x0:x1]
    mk_crop = binary_mask[y0:y1, x0:x1]

    # Geometric transform on foreground + mask together
    if allow_flip and rng.random() < 0.5:
        fg_crop = np.fliplr(fg_crop)
        mk_crop = np.fliplr(mk_crop)
    if allow_flip and rng.random() < 0.5:
        fg_crop = np.flipud(fg_crop)
        mk_crop = np.flipud(mk_crop)

    # Pad crop before arbitrary rotation so corners are never clipped
    ch, cw = fg_crop.shape[:2]
    diag = int(np.ceil(np.hypot(ch, cw))) + 4
    pad_fg = np.zeros((diag, diag, 3), dtype=np.uint8)
    pad_mk = np.zeros((diag, diag), dtype=np.uint8)
    py, px = (diag - ch) // 2, (diag - cw) // 2
    pad_fg[py : py + ch, px : px + cw] = fg_crop
    pad_mk[py : py + ch, px : px + cw] = mk_crop

    angle = float(rng.uniform(-rotate_deg, rotate_deg))
    rot_mat = cv2.getRotationMatrix2D((diag / 2.0, diag / 2.0), angle, 1.0)
    rot_fg = cv2.warpAffine(pad_fg, rot_mat, (diag, diag), flags=cv2.INTER_LINEAR, borderValue=(0, 0, 0))
    rot_mk = cv2.warpAffine(pad_mk, rot_mat, (diag, diag), flags=cv2.INTER_NEAREST, borderValue=0)

    # Re-tighten after rotation
    rys, rxs = np.nonzero(rot_mk)
    if not len(rxs):
        out_img = _apply_lighting_and_shadow(canvas, rng)
        return out_img, np.zeros((output_size, output_size), dtype=np.uint8)
    ry0, ry1 = int(rys.min()), int(rys.max()) + 1
    rx0, rx1 = int(rxs.min()), int(rxs.max()) + 1
    rot_fg = rot_fg[ry0:ry1, rx0:rx1]
    rot_mk = rot_mk[ry0:ry1, rx0:rx1]

    # Scale relative to output canvas
    rh, rw = rot_mk.shape
    target_long = max(16, int(round(output_size * float(rng.uniform(*scale_range)))))
    target_long = min(target_long, output_size - 4)
    sc = target_long / max(rh, rw)
    nw = max(4, int(round(rw * sc)))
    nh = max(4, int(round(rh * sc)))
    scaled_fg = cv2.resize(rot_fg, (nw, nh), interpolation=cv2.INTER_LINEAR)
    scaled_mk = (cv2.resize(rot_mk, (nw, nh), interpolation=cv2.INTER_NEAREST) > 0).astype(np.uint8) * 255

    # Random translation inside canvas
    max_y = max(0, output_size - nh)
    max_x = max(0, output_size - nw)
    top = int(rng.integers(0, max_y + 1))
    left = int(rng.integers(0, max_x + 1))

    full_fg = np.zeros((output_size, output_size, 3), dtype=np.uint8)
    full_mk = np.zeros((output_size, output_size), dtype=np.uint8)
    full_fg[top : top + nh, left : left + nw] = scaled_fg
    full_mk[top : top + nh, left : left + nw] = scaled_mk

    # Subtle contact drop-shadow beneath the grain
    if include_drop_shadow and rng.random() < 0.7:
        dx = int(rng.integers(-3, 4))
        dy = int(rng.integers(1, 5))
        shift_mat = np.float32([[1, 0, dx], [0, 1, dy]])
        sh = cv2.warpAffine(full_mk.astype(np.float32) / 255.0, shift_mat, (output_size, output_size))
        sh = cv2.GaussianBlur(sh, (9, 9), 0)
        strength = float(rng.uniform(0.18, 0.42))
        canvas = np.clip(canvas.astype(np.float32) * (1.0 - strength * sh[..., None]), 0, 255).astype(np.uint8)

    # Mild foreground exposure matching so pasted grain does not glow unnaturally
    fg_float = full_fg.astype(np.float32)
    fg_gain = float(rng.uniform(0.80, 1.15))
    fg_float = np.clip(fg_float * fg_gain, 0, 255)

    # Soft alpha feathering for realistic anti-aliased edge while keeping binary output mask
    alpha = full_mk.astype(np.float32) / 255.0
    if feather_px >= 3:
        k = feather_px if feather_px % 2 == 1 else feather_px + 1
        alpha = cv2.GaussianBlur(alpha, (k, k), 0)
        alpha = np.where(full_mk > 0, np.maximum(alpha, 0.65), alpha)

    comp = fg_float * alpha[..., None] + canvas.astype(np.float32) * (1.0 - alpha[..., None])
    comp = _apply_lighting_and_shadow(comp, rng)

    if rng.random() < blur_prob:
        k = int(rng.choice([3, 5]))
        comp = cv2.GaussianBlur(comp, (k, k), 0)

    return comp, full_mk


def mask_out_foreground(rgb: np.ndarray, mask: np.ndarray, fill_mode: str = "mean") -> np.ndarray:
    """Background-only diagnostic transform: remove foreground pixels, keeping background context."""
    fg = mask > 0
    out = rgb.copy()
    if not fg.any():
        return out
    if fill_mode == "zero":
        out[fg] = 0
    else:
        bg = rgb[~fg]
        fill = bg.mean(axis=0).astype(np.uint8) if len(bg) else np.array([127, 127, 127], dtype=np.uint8)
        out[fg] = fill
    return out


def mask_out_background(rgb: np.ndarray, mask: np.ndarray) -> np.ndarray:
    """Foreground-only diagnostic transform: keep only segmented foreground pixels on black."""
    return np.where((mask > 0)[..., None], rgb, 0).astype(np.uint8)
