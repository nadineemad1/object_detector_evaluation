"""Assignment 4, Section 2: box corners and IoU (TODOs 2.1 and 2.2)."""
from __future__ import annotations

import numpy as np


def to_corners(boxes_xywh):
    """Convert COCO boxes to corners.

    Parameters
    ----------
    boxes_xywh : (N, 4) array-like
        COCO boxes, one per row: x and y of the top-left corner, then the width and the height, in pixels
        (x to the right, y down).

    Returns
    -------
    corners : (N, 4) float64 array
        The same boxes as (x1, y1, x2, y2): the top-left corner and the bottom-right corner,
        with x2 = x + width and y2 = y + height. An empty input gives a (0, 4) array.
    """
    b = np.asarray(boxes_xywh, dtype=np.float64).reshape(-1, 4)
    # STUDENT BEGIN 2.1
    corners = b.copy()
    corners[:, 2] = b[:, 0] + b[:, 2]   # x2 = x + width
    corners[:, 3] = b[:, 1] + b[:, 3]   # y2 = y + height
    return corners
    # STUDENT END 2.1


def iou(box, boxes):
    """Intersection over union of one box with each of many boxes (Lecture 17, p9).

    Parameters
    ----------
    box : (4,) array-like
        One box as corners (x1, y1, x2, y2).
    boxes : (M, 4) array-like
        M boxes as corners.

    Returns
    -------
    overlap : (M,) float64 array
        The area of the intersection of A and B over the area of their union, for the box A and each box B,
        between 0 and 1. A box's area is
        (x2 - x1) * (y2 - y1). Boxes that do not overlap, or only touch along an edge, give 0. If both
        areas are 0 the result is 0. An empty `boxes` gives a (0,) array.
    """
    a = np.asarray(box, dtype=np.float64).reshape(4)
    b = np.asarray(boxes, dtype=np.float64).reshape(-1, 4)
    # STUDENT BEGIN 2.2
    # intersection rectangle between box a and each box in b
    ix1 = np.maximum(a[0], b[:, 0])
    iy1 = np.maximum(a[1], b[:, 1])
    ix2 = np.minimum(a[2], b[:, 2])
    iy2 = np.minimum(a[3], b[:, 3])

    # clip at 0 so boxes that do not overlap (or only touch) give 0
    inter = np.clip(ix2 - ix1, 0, None) * np.clip(iy2 - iy1, 0, None)

    area_a = (a[2] - a[0]) * (a[3] - a[1])
    area_b = (b[:, 2] - b[:, 0]) * (b[:, 3] - b[:, 1])
    union = area_a + area_b - inter

    overlap = np.zeros(len(b), dtype=np.float64)
    np.divide(inter, union, out=overlap, where=union > 0)   # if union is 0 the iou stays 0
    return overlap
    # STUDENT END 2.2
