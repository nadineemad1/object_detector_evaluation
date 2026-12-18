"""Assignment 4, Section 2: resolve overlapping detections with non-maximum suppression (TODO 2.3)."""
from __future__ import annotations

import numpy as np

from boxes import iou


def nms(boxes, scores, threshold):
    """Greedy non-maximum suppression on the detections of one class in one image (Lecture 17, p35 and p42).

    Parameters
    ----------
    boxes : (N, 4) array
        The boxes as corners (x1, y1, x2, y2).
    scores : (N,) array
        Their scores.
    threshold : float
        The overlap above which a lower-scoring box is removed, for example 0.5.

    Returns
    -------
    keep : (K,) int array
        The indices of the boxes kept, in decreasing score.

    The rule
    --------
    Take the boxes in decreasing score. Equal scores keep the order they were given in (a stable sort).
    Keep the first box still in the list, then remove from the list every other box whose IoU with it is
    above `threshold`. Repeat until the list is empty. An empty input gives an empty array.
    """
    boxes = np.asarray(boxes, dtype=np.float64).reshape(-1, 4)
    scores = np.asarray(scores, dtype=np.float64).reshape(-1)
    keep = []
    # STUDENT BEGIN 2.3
    order = np.argsort(-scores, kind="stable")      # highest score first (stable for ties)
    while order.size > 0:
        best = order[0]
        keep.append(int(best))                       # keep the most confident box still in the list
        rest = order[1:]
        if rest.size == 0:
            break
        overlap = iou(boxes[best], boxes[rest])
        order = rest[overlap <= threshold] # remove boxes if iou more than threshold
    # STUDENT END 2.3
    return np.asarray(keep, dtype=int)
