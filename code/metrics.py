"""Assignment 4, Section 3: precision, recall, AP, mAP, and AP over the COCO thresholds (TODOs 3.2 to 3.5)."""
from __future__ import annotations

import numpy as np


def precision_recall(correct, n_gt):
    """Precision and recall along a ranked list (Lecture 17, p10 and p11).

    Parameters
    ----------
    correct : (K,) bool array
        One class's detections in decreasing score, True for correct. Detections set aside by the
        crowd step are already removed.
    n_gt : int
        The number of true boxes of the class (at least 1).

    Returns
    -------
    precision, recall : (K,) float64 arrays
        After the k-th detection: precision = (correct among the first k) / k and
        recall = (correct among the first k) / n_gt. An empty list gives two (0,) arrays.
    """
    correct = np.asarray(correct, dtype=bool).reshape(-1)
    # STUDENT BEGIN 3.2
    tp = np.cumsum(correct).astype(np.float64)
    k = np.arange(1, len(correct) + 1, dtype=np.float64)
    return tp / k, tp / n_gt
    # STUDENT END 3.2


def average_precision(precision, recall):
    """Average precision: the area under the precision-recall curve (Lecture 17, p12 and p13), computed as COCO's
    evaluation computes it, at 101 recall levels.

    Parameters
    ----------
    precision, recall : (K,) arrays
        From `precision_recall`. Recall never decreases along the list.

    Returns
    -------
    ap : float
        First make precision non-increasing from the right: each value becomes the largest precision at
        its own position or any later one. Then, for each recall level r = 0, 0.01, 0.02, ..., 1
        (101 levels, `levels` below), take that precision at the first position whose recall is at least r, or 0 if the
        list never reaches r. AP is the mean of these 101 values. An empty list gives 0.
        Use `levels` as given, as pycocotools does: in floating point a few levels sit slightly above their
        decimal value (the level 0.35 is 0.35000000000000003), so a recall of exactly 0.35 does not reach it.
    """
    precision = np.asarray(precision, dtype=np.float64).reshape(-1)
    recall = np.asarray(recall, dtype=np.float64).reshape(-1)
    levels = np.linspace(0.0, 1.0, 101)
    # STUDENT BEGIN 3.3
    if len(precision) == 0:
      return 0.0
    p = np.maximum.accumulate(precision[::-1])[::-1]
    pos = np.searchsorted(recall, levels, side="left")
    sampled = np.zeros(len(levels))
    reached = pos < len(recall)
    sampled[reached] = p[pos[reached]]
    return float(sampled.mean())
    # STUDENT END 3.3


def mean_ap(ap_by_class, boxes_by_class):
    """Mean average precision over the classes (Lecture 17, p15).

    Parameters
    ----------
    ap_by_class : dict
        Class name to AP, for the classes that had at least one detection.
    boxes_by_class : dict
        Class name to the number of true boxes of that class in the subset.

    Returns
    -------
    map_ : float
        The mean of AP over the classes with at least one true box. A class with boxes but no
        entry in `ap_by_class` counts as 0. Classes with no boxes are left out. If no class has a box,
        return 0.
    """
    # STUDENT BEGIN 3.4
    classes = [c for c, n in boxes_by_class.items() if n > 0]
    if not classes:
        return 0.0
    return float(np.mean([ap_by_class.get(c, 0.0) for c in classes]))
    # STUDENT END 3.4


THRESHOLDS = np.linspace(0.5, 0.95, 10)     # 0.50, 0.55, ..., 0.95, exactly as COCO's evaluation makes them


def ap_over_thresholds(map_at, thresholds=THRESHOLDS):
    """COCO's AP: the mean of mAP over COCO's IoU thresholds 0.50, 0.55, ..., 0.95. Lecture 17 (p14) averages AP
    over several overlap thresholds, and these ten are COCO's.

    Parameters
    ----------
    map_at : function
        map_at(t) returns the mAP of one detector at IoU threshold t. The runner passes your own pipeline
        (your match, precision_recall, average_precision and mean_ap, with the crowd step), so you only call it.
    thresholds : (T,) array
        Use the default, `THRESHOLDS`, as given.

    Returns
    -------
    per_threshold : (T,) float64 array
        mAP at each threshold, in the order of `thresholds`.
    mean : float
        Their mean: COCO's AP.
    """
    # STUDENT BEGIN 3.5
    per_threshold = np.array([map_at(t) for t in thresholds], dtype=np.float64)
    return per_threshold, float(per_threshold.mean())
    # STUDENT END 3.5
