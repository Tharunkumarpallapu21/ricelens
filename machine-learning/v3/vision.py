"""Aspect-preserving preprocessing, segmentation masks and component extraction."""
import cv2
import numpy as np

SIZE = 192
SEG_THRESHOLD = 0.5

def letterbox(array, size=SIZE, mask=False):
    h, w = array.shape[:2]
    scale = size / max(h, w)
    nh = max(1, int(h * scale + 0.5))
    nw = max(1, int(w * scale + 0.5))
    resized = cv2.resize(array, (nw, nh), interpolation=cv2.INTER_NEAREST if mask else cv2.INTER_LINEAR)
    shape = (size, size) + array.shape[2:]
    canvas = np.zeros(shape, dtype=array.dtype)
    y, x = (size - nh) // 2, (size - nw) // 2
    canvas[y:y+nh, x:x+nw] = resized
    return canvas

def masked_crop(rgb, mask, size=SIZE):
    """Crop the segmented bulk sample; preserve aspect ratio and remove background."""
    ys, xs = np.nonzero(mask)
    if not len(xs):
        return None
    foreground = np.where(mask[..., None], rgb, 0)
    return letterbox(foreground[ys.min():ys.max()+1, xs.min():xs.max()+1], size)

def grain_candidates(rgb, mask, min_area=8):
    """Extract separated connected regions for review, NOT guaranteed individual kernels.
    Touching grains require instance-level annotation/segmentation; never invent counts."""
    count, labels, stats, _ = cv2.connectedComponentsWithStats(mask.astype(np.uint8), 8)
    crops = []
    for k in range(1, count):
        if stats[k, cv2.CC_STAT_AREA] >= min_area:
            crops.append(masked_crop(rgb, labels == k))
    return crops

def prepare_sample(rgb, mask):
    return letterbox(rgb), (letterbox(mask, mask=True) > 0).astype(np.float32)
