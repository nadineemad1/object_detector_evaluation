"""Assignment 4, Section 3: correct or wrong, by the lecture's matching rule (TODO 3.1)."""
from __future__ import annotations

import numpy as np

from boxes import iou


def match(det_boxes, det_scores, det_images, gt_boxes, gt_images, iou_threshold=0.5):
    """Mark each detection of one class correct or wrong (Lecture 17, p10 and p15).

    Parameters
    ----------
    det_boxes : (D, 4) array
        The class's detections over all images, as corners (x1, y1, x2, y2).
    det_scores : (D,) array
        Their scores. Higher means more confident.
    det_images : (D,) array
        The image id of each detection.
    gt_boxes : (G, 4) array
        The class's true boxes over all images, as corners. Crowd regions are not included.
    gt_images : (G,) array
        The image id of each true box.
    iou_threshold : float
        0.5 for AP50.

    Returns
    -------
    correct : (D,) bool array
        In the order the detections were given (not sorted).

    The rule
    --------
    Lecture 17 (p10) gives the best IoU, the 0.5 line, and one correct detection per box. The order
    and the tie rules are this assignment's.

    Take the detections in decreasing score. Equal scores keep the order they were given in
    (a stable sort). For each detection, find the true box of the same image with the highest
    IoU (use `iou`), whether or not that box is already taken. If two IoUs are equal, take the box
    listed first. The detection is correct if that IoU is above `iou_threshold` and that box is not yet
    taken. The box then becomes taken. Otherwise the detection is wrong: a poor box, or a second
    detection of a box already taken. A detection with no true box in its image is wrong.
    """
    det_boxes = np.asarray(det_boxes, dtype=np.float64).reshape(-1, 4)
    det_scores = np.asarray(det_scores, dtype=np.float64).reshape(-1)
    det_images = np.asarray(det_images).reshape(-1)
    gt_boxes = np.asarray(gt_boxes, dtype=np.float64).reshape(-1, 4)
    gt_images = np.asarray(gt_images).reshape(-1)
    correct = np.zeros(len(det_boxes), dtype=bool)
    # STUDENT BEGIN 3.1
    order = np.argsort(-det_scores, kind="stable")
    taken = np.zeros(len(gt_boxes), dtype=bool)
    for d in order:
      same_image = np.flatnonzero(gt_images == det_images[d])
      if len(same_image) == 0:
        continue
      overlaps = iou(det_boxes[d], gt_boxes[same_image])
      best = int(np.argmax(overlaps))
      g = same_image[best]
      if overlaps[best] > iou_threshold and not taken[g]:
        correct[d] = True
        taken[g] = True
    # STUDENT END 3.1
    return correct
