"""Bounded outline evidence only; pixels do not identify a control or its meaning."""

import cv2
import numpy as np

from .types import NormalizedRect

_MAX_SIDE = 960
_MIN_SIDE = 6


def observe_regions(frame: np.ndarray, roi: NormalizedRect | None, limit: int) -> tuple[int, list[dict]]:
    height, width = frame.shape[:2]
    if not height or not width:
        return 0, []
    if roi is None:
        ox, oy, cw, ch = 0, 0, width, height
    else:
        bounds = roi.to_pixel(width, height)
        ox, oy, cw, ch = bounds.x, bounds.y, bounds.width, bounds.height
    if not cw or not ch:
        return 0, []
    crop = frame[oy:oy + ch, ox:ox + cw]
    ratio = min(1.0, _MAX_SIDE / max(cw, ch))
    sw, sh = max(1, round(cw * ratio)), max(1, round(ch * ratio))
    if ratio < 1:
        crop = cv2.resize(crop, (sw, sh), interpolation=cv2.INTER_AREA)
    if min(sw, sh) < _MIN_SIDE:
        return 0, []
    gray = cv2.cvtColor(crop, cv2.COLOR_BGR2GRAY)
    edges = cv2.Canny(gray, 20, 40)
    contours, _ = cv2.findContours(edges, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    boxes = set()
    for contour in contours:
        x, y, w, h = cv2.boundingRect(contour)
        # Skip frame-spanning edges and incomplete outlines cut by the crop.
        if not (_MIN_SIDE <= w <= sw / 2 and _MIN_SIDE <= h <= sh / 2
                and x > 0 and y > 0 and x + w < sw and y + h < sh
                and cv2.arcLength(contour, True) >= 2 * min(w, h)):
            continue
        boxes.add((x, y, w, h))

    ranked = sorted(boxes, key=lambda box: (box[1], box[0], box[2], box[3]))
    return len(ranked), [{
        "bbox_normalized": {
            "x": (ox + x * cw / sw) / width, "y": (oy + y * ch / sh) / height,
            "width": w * cw / sw / width, "height": h * ch / sh / height,
        },
        "region_kind": "unclassified",
        "interactivity_verified": False,
    } for x, y, w, h in ranked[:limit]]
