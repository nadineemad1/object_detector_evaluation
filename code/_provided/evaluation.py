"""Supplied: resolves raw detections with your NMS, scores them with your functions, labels the mistakes with your
error rule, and gives pycocotools' numbers for comparison.

Resolving (Section 2): for each image and class, your `nms` at the given threshold, then at most 100 boxes per image,
the most confident first (COCO's own limit).

Scoring (Section 3), for each class, in this order (the README and the docstrings state it):
  1. Your `match` runs on the ordinary boxes only, so every detection becomes correct or wrong.
  2. The crowd step looks at the wrong detections only. It sets one aside when the part of it inside a crowd
     region of its class reaches the threshold (intersection over the detection's own area, as COCO does).
  3. The set-aside detections are dropped before `precision_recall`.
"""
from __future__ import annotations

import collections
import contextlib
import copy
import io

import numpy as np

PER_IMAGE = 100
SIZES = (("small", 0, 32 ** 2), ("medium", 32 ** 2, 96 ** 2), ("large", 96 ** 2, float("inf")))
# COCO's three size buckets, applied here to the area of the box (width x height). COCO itself measures the object's
# outline, which this assignment does not use.


def _by_class(detections):
    out = {}
    for d in detections:
        out.setdefault(d["category_id"], []).append(d)
    return out


def _inside_fraction(box, regions):
    """Intersection of `box` with each region, over the area of `box` (COCO's measure for crowd regions)."""
    if len(regions) == 0:
        return np.zeros(0)
    iw = np.clip(np.minimum(box[2], regions[:, 2]) - np.maximum(box[0], regions[:, 0]), 0, None)
    ih = np.clip(np.minimum(box[3], regions[:, 3]) - np.maximum(box[1], regions[:, 1]), 0, None)
    area = (box[2] - box[0]) * (box[3] - box[1])
    return iw * ih / area if area > 0 else np.zeros(len(regions))


def crowd_step(det_boxes, det_images, correct, crowd_boxes, crowd_images, iou_threshold):
    """Step 2: set aside wrong detections lying in a crowd region. Returns a bool mask over the detections."""
    set_aside = np.zeros(len(det_boxes), dtype=bool)
    if len(crowd_boxes) == 0:
        return set_aside
    for k in np.flatnonzero(~correct):
        regions = crowd_boxes[crowd_images == det_images[k]]
        if len(regions) and _inside_fraction(det_boxes[k], regions).max() >= iou_threshold:
            set_aside[k] = True
    return set_aside


def evaluate(detections, subset, iou_threshold=0.5, keep_curves=("person",)):
    """Score one detector with your functions. Returns per-class AP, mAP and the crowd-step counts."""
    from boxes import to_corners
    from matching import match
    from metrics import average_precision, mean_ap, precision_recall

    dets = _by_class(detections)
    per_class, curves = {}, {}
    set_aside_total = 0
    for cid, name in sorted(subset.class_names.items()):
        gts = subset.boxes.get(cid, [])
        if not gts:
            continue
        gt_images = np.array([i for i, _ in gts])
        gt_boxes = to_corners([b for _, b in gts])
        ds = dets.get(cid, [])
        det_boxes = to_corners([d["bbox"] for d in ds])
        det_scores = np.array([d["score"] for d in ds], dtype=np.float64)
        det_images = np.array([d["image_id"] for d in ds])
        correct = np.asarray(match(det_boxes, det_scores, det_images, gt_boxes, gt_images, iou_threshold),
                             dtype=bool)
        crowds = subset.crowds.get(cid, [])
        crowd_images = np.array([i for i, _ in crowds])
        crowd_boxes = to_corners([b for _, b in crowds])
        set_aside = crowd_step(det_boxes, det_images, correct, crowd_boxes, crowd_images, iou_threshold)
        keep = ~set_aside
        order = np.argsort(-det_scores[keep], kind="stable")
        ranked = correct[keep][order]
        precision, recall = precision_recall(ranked, len(gts))
        ap = average_precision(precision, recall) if len(ds) else 0.0
        per_class[name] = {"boxes": len(gts), "detections": len(ds), "set_aside": int(set_aside.sum()),
                           "correct": int(ranked.sum()), "ap": float(ap)}
        set_aside_total += int(set_aside.sum())
        if name in keep_curves:
            curves[name] = {"precision": np.asarray(precision).tolist(), "recall": np.asarray(recall).tolist()}
    ap_by_class = {n: v["ap"] for n, v in per_class.items() if v["detections"] > 0}
    m = mean_ap(ap_by_class, subset.boxes_by_class())
    return {"iou_threshold": iou_threshold, "map": float(m), "classes": per_class, "curves": curves,
            "set_aside": set_aside_total}


def pycoco(detections, subset, iou_threshold=0.5):
    """pycocotools' numbers on the same detections: AP50, AP75, AP over 0.50:0.95, and AP per class."""
    from pycocotools.coco import COCO
    from pycocotools.cocoeval import COCOeval
    gt = COCO()
    gt.dataset = copy.deepcopy(subset.raw)
    with contextlib.redirect_stdout(io.StringIO()):
        gt.createIndex()
        if not detections:
            return {"AP": 0.0, "AP50": 0.0, "AP75": 0.0, "classes": {}}
        dt = gt.loadRes(copy.deepcopy(detections))
        e = COCOeval(gt, dt, "bbox")
        e.params.imgIds = list(subset.image_ids)
        e.evaluate()
        e.accumulate()
        e.summarize()
    t = int(np.argmin(np.abs(e.params.iouThrs - iou_threshold)))
    classes = {}
    for k, cid in enumerate(e.params.catIds):
        p = e.eval["precision"][t, :, k, 0, 2]
        if (p > -1).any():
            classes[subset.class_names[cid]] = float(p[p > -1].mean())
    return {"AP": float(e.stats[0]), "AP50": float(e.stats[1]), "AP75": float(e.stats[2]), "classes": classes}


def resolve(raw, threshold, per_image=PER_IMAGE):
    """Section 2: your `nms` on each image and class at `threshold` (None keeps every box), then the most confident
    `per_image` boxes of each image."""
    from boxes import to_corners
    from nms import nms
    groups = collections.defaultdict(list)
    for d in raw:
        groups[(d["image_id"], d["category_id"])].append(d)
    kept = collections.defaultdict(list)
    for (image_id, _), ds in groups.items():
        if threshold is None:
            kept[image_id] += ds
            continue
        keep = np.asarray(nms(to_corners([d["bbox"] for d in ds]), np.array([d["score"] for d in ds]), threshold),
                          dtype=int)
        kept[image_id] += [ds[k] for k in keep]
    out = []
    for image_id in sorted(kept):
        out += sorted(kept[image_id], key=lambda d: -d["score"])[:per_image]
    return out


def size_of(box_xywh):
    area = box_xywh[2] * box_xywh[3]
    return next(name for name, lo, hi in SIZES if lo <= area < hi)


def wrong_detections(detections, subset):
    """Every detection your `match` marks wrong at IoU above 0.5 and the crowd step does not set aside, as
    (score, detection), the most confident first."""
    from boxes import to_corners
    from matching import match
    dets = _by_class(detections)
    out = []
    for cid in sorted(subset.class_names):
        ds = dets.get(cid, [])
        if not ds:
            continue
        gts = subset.boxes.get(cid, [])
        gt_boxes = to_corners([b for _, b in gts])
        gt_images = np.array([i for i, _ in gts])
        det_boxes = to_corners([d["bbox"] for d in ds])
        det_images = np.array([d["image_id"] for d in ds])
        correct = np.asarray(match(det_boxes, np.array([d["score"] for d in ds]), det_images, gt_boxes, gt_images,
                                   0.5), dtype=bool)
        crowds = subset.crowds.get(cid, [])
        aside = crowd_step(det_boxes, det_images, correct, to_corners([b for _, b in crowds]),
                           np.array([i for i, _ in crowds]), 0.5)
        out += [(ds[k]["score"], ds[k]) for k in np.flatnonzero(~correct & ~aside)]
    out.sort(key=lambda x: -x[0])
    return out


def breakdown(detections, subset):
    """Section 4, the lecture's error analysis (p152): for each class with N boxes, its N most confident detections,
    each labelled "correct" by your `match` (IoU above 0.5) or by your `error_kind`. Detections the crowd step sets
    aside are left out. Returns a list of (kind, detection), pooled over the classes."""
    from boxes import to_corners
    from errors import error_kind
    from matching import match
    by_image = collections.defaultdict(list)
    for cid, lst in subset.boxes.items():
        for image_id, b in lst:
            by_image[image_id].append((cid, b))
    dets = _by_class(detections)
    out = []
    for cid in sorted(subset.class_names):
        gts = subset.boxes.get(cid, [])
        ds = dets.get(cid, [])
        if not gts or not ds:
            continue
        det_boxes = to_corners([d["bbox"] for d in ds])
        det_images = np.array([d["image_id"] for d in ds])
        scores = np.array([d["score"] for d in ds])
        correct = np.asarray(match(det_boxes, scores, det_images, to_corners([b for _, b in gts]),
                                   np.array([i for i, _ in gts]), 0.5), dtype=bool)
        crowds = subset.crowds.get(cid, [])
        aside = crowd_step(det_boxes, det_images, correct, to_corners([b for _, b in crowds]),
                           np.array([i for i, _ in crowds]), 0.5)
        ranked = [k for k in np.argsort(-scores, kind="stable") if not aside[k]][:len(gts)]
        for k in ranked:
            d = ds[k]
            if correct[k]:
                out.append(("correct", d))
                continue
            boxes = by_image.get(d["image_id"], [])
            others = [(c, b) for c, b in boxes if c != cid]
            kind = error_kind(det_boxes[k], to_corners([b for c, b in boxes if c == cid]),
                              to_corners([b for _, b in others]))
            out.append((kind, d))
    return out


def never_found(detections, subset):
    """Section 4: boxes that no detection of their class reaches at IoU above 0.5 (at any score), by box size.
    Returns {size: (never found, boxes)}."""
    from boxes import iou, to_corners
    dets = collections.defaultdict(list)
    for d in detections:
        dets[(d["image_id"], d["category_id"])].append(d["bbox"])
    counts = {name: [0, 0] for name, _, _ in SIZES}
    for cid, lst in subset.boxes.items():
        for image_id, b in lst:
            s = size_of(b)
            counts[s][1] += 1
            mine = dets.get((image_id, cid))
            if not mine or np.max(iou(to_corners([b])[0], to_corners(mine))) <= 0.5:
                counts[s][0] += 1
    return {k: tuple(v) for k, v in counts.items()}
