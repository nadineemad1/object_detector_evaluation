"""Assignment 4, Section 4: what kind of mistake is a wrong detection? (TODO 4.1)"""
from __future__ import annotations

import numpy as np

from boxes import iou

KINDS = ("correct", "duplicate", "loc", "confused", "background")


def error_kind(box, own_boxes, other_boxes):
    """Label one wrong detection as the lecture's error analysis does (Lecture 17, p152), with duplicates as a type of their own.

    Parameters
    ----------
    box : (4,) array
        The wrong detection, as corners (x1, y1, x2, y2).
    own_boxes : (M, 4) array
        The true boxes of the detection's own class in its image. M may be 0.
    other_boxes : (K, 4) array
        The true boxes of every other class in its image. K may be 0.

    Returns
    -------
    kind : str
        The first of these that applies, in this order:
        "duplicate"   its best IoU with `own_boxes` is above 0.5 (that box was taken by a more confident detection)
        "loc"         its best IoU with `own_boxes` is above 0.1: the right class, badly placed
        "confused"    its best IoU with `other_boxes` is above 0.1: an object of another class taken for this one
        "background"  none of these: no object overlaps it by more than 0.1
    """
    own_boxes = np.asarray(own_boxes, dtype=np.float64).reshape(-1, 4)
    other_boxes = np.asarray(other_boxes, dtype=np.float64).reshape(-1, 4)
    # STUDENT BEGIN 4.1

    box = np.asarray(box, dtype=np.float64).reshape(1, 4)
    best_own = np.max(iou(box, own_boxes), initial=0.0)
    best_other = np.max(iou(box, other_boxes), initial=0.0)

    if best_own > 0.5:
        return "duplicate"
    if best_own > 0.1:
        return "loc"
    if best_other > 0.1:
        return "confused"
    return "background"

    # STUDENT END 4.1
