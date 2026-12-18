"""Checks for the ten Assignment 4 TODOs.

Examples
--------
python code/check.py setup
python code/check.py section2
python code/check.py 2.3
python code/check.py all

Each check runs small cases whose answers are worked by hand. Check 1.1 runs your run_detector on three images with
SSDlite (it downloads its 14 MB of weights once) and compares the boxes with ours. The last check, "pipeline", runs your
NMS and your scoring together on a fixed sample of raw detections shipped in data/reference (50 images, all three
detectors) and compares every class's AP, and the error analysis, with the expected values.
"""
from __future__ import annotations

import argparse
import importlib
import json
import os
import sys
import time

import numpy as np

CODE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

# The worked case of the README: one image, one class, four boxes, six ranked detections.
W3_GT = [(0, 0, 10, 10), (20, 0, 30, 10), (40, 0, 50, 10), (60, 0, 70, 10)]
W3_DET = [(0, 1, 10, 11), (1, 0, 11, 10), (80, 0, 90, 10), (22, 0, 32, 10), (40, 2, 50, 12), (65, 0, 75, 10)]
W3_SCORES = [0.9, 0.8, 0.7, 0.6, 0.5, 0.4]
W3_CORRECT = [True, False, False, True, True, False]
W3_PRECISION = [1, 1 / 2, 1 / 3, 2 / 4, 3 / 5, 3 / 6]
W3_RECALL = [1 / 4, 1 / 4, 1 / 4, 2 / 4, 3 / 4, 3 / 4]
W3_AP = 56 / 101
# An NMS example: four boxes along a row, by decreasing score.
NMS_BOXES = [(0, 0, 10, 10), (2, 0, 12, 10), (6, 0, 16, 10), (7, 0, 17, 10)]
NMS_SCORES = [0.9, 0.8, 0.7, 0.6]


PARTS = {"section1": ("1.1",), "section2": ("2.1", "2.2", "2.3"),
         "section3": ("3.1", "3.2", "3.3", "3.4", "3.5", "crowd"), "section4": ("4.1", "pipeline")}


def same(got, want, message, atol=1e-9):
    got = np.asarray(got, dtype=float)
    want = np.asarray(want, dtype=float)
    if got.shape != want.shape:
        raise AssertionError(f"{message}: shape {got.shape}, expected {want.shape}")
    if not np.allclose(got, want, atol=atol, rtol=0, equal_nan=True):
        raise AssertionError(f"{message}: got {np.round(got, 6).tolist()}, expected {np.round(want, 6).tolist()}")


def equal(got, want, message):
    if got != want:
        raise AssertionError(f"{message}: got {got!r}, expected {want!r}")


def run_checks(selector="all"):
    sys.path.insert(0, CODE)
    for name in ("boxes", "nms", "matching", "metrics", "errors", "detect"):
        sys.modules.pop(name, None)
    results = []

    def check(qid, name, fn):
        if selector not in ("all", qid) and qid not in PARTS.get(selector, ()):
            return
        if qid == "setup" and selector != "setup":
            return
        t0 = time.perf_counter()
        try:
            detail = fn()
            results.append({"question": qid, "name": name, "status": "PASS", "details": detail or "",
                            "seconds": round(time.perf_counter() - t0, 3)})
        except NotImplementedError as e:
            results.append({"question": qid, "name": name, "status": "TODO", "error": str(e)})
        except Exception as e:  # noqa: BLE001
            results.append({"question": qid, "name": name, "status": "FAIL", "error": f"{type(e).__name__}: {e}"})

    def setup():
        notes = [f"Python {sys.version.split()[0]}"]
        if sys.version_info < (3, 10):
            raise AssertionError("Python 3.10 or newer is needed")
        import torch
        import torchvision
        notes.append(f"torch {torch.__version__}, torchvision {torchvision.__version__}")
        if not torchvision.__version__.startswith("0.26"):
            notes.append("(the course tested torchvision 0.26)")
        import pycocotools  # noqa: F401
        from _provided import data
        sub = data.Subset()
        missing = sum(not os.path.exists(sub.path(i)) for i in sub.image_ids)
        if missing:
            raise AssertionError(f"{missing} of the 500 images are missing: run python code/run.py fetch")
        notes.append("all 500 images present")
        hub = os.path.join(torch.hub.get_dir(), "checkpoints")
        have = sum(os.path.exists(os.path.join(hub, f)) for f in data.WEIGHT_FILES)
        notes.append(f"{have} of 3 weight files already downloaded"
                     + (" (the rest download on first use)" if have < 3 else ""))
        return ", ".join(notes)

    def c11():
        detect = importlib.import_module("detect")
        from _provided import data, detectors
        try:
            detect.run_detector(None, None, [])          # an untouched TODO shows as TODO, not as missing images
        except NotImplementedError:
            raise
        except Exception:  # noqa: BLE001
            pass
        with open(os.path.join(data.REFERENCE, "runner_ssdlite.json"), encoding="utf-8") as f:
            ref = json.load(f)
        sub = data.Subset()
        if any(not os.path.exists(sub.path(i)) for i in ref["image_ids"]):
            raise AssertionError("the images are missing: run python code/run.py fetch first")
        model, preprocess, _ = detectors.load("ssdlite")
        dets, seconds = detect.run_detector(model, preprocess, [(i, sub.path(i)) for i in ref["image_ids"]])
        equal(len(list(seconds)), len(ref["image_ids"]), "one time per image")
        if not dets:
            raise AssertionError("no detections returned")
        for d in dets[:5]:
            equal(sorted(d), ["bbox", "category_id", "image_id", "score"], "the keys of a detection")
            equal(len(d["bbox"]), 4, "a box has 4 numbers")
        mine = [d for d in ref["detections"] if d["score"] >= 0.2]
        theirs = {}
        for d in dets:
            theirs.setdefault((int(d["image_id"]), int(d["category_id"])), []).append(d)
        found = 0
        for d in mine:
            for t in theirs.get((d["image_id"], d["category_id"]), []):
                if (max(abs(float(a) - b) for a, b in zip(t["bbox"], d["bbox"])) < 0.5
                        and abs(float(t["score"]) - d["score"]) < 0.01):
                    found += 1
                    break
        if found < 0.98 * len(mine):
            raise AssertionError(f"only {found} of our {len(mine)} boxes scoring at least 0.2 have a match in yours "
                                 "(same image and class, box within half a pixel). Check the box format "
                                 "(x, y, width, height) and that the labels are stored as they come.")
        if abs(len(dets) - len(ref["detections"])) > 0.02 * len(ref["detections"]) + 2:
            raise AssertionError(f"{len(dets)} boxes against our {len(ref['detections'])}")
        if found == len(mine):
            return (f"SSDlite on 3 images: all {len(mine)} of our boxes scoring at least 0.2 are in yours "
                    f"({len(dets)} boxes in all)")
        return f"{found} of our {len(mine)} boxes scoring at least 0.2 are in yours ({len(dets)} boxes in all)"

    def c21():
        boxes = importlib.import_module("boxes")
        same(boxes.to_corners([[10, 20, 30, 40], [0.5, 1.5, 2, 3]]), [[10, 20, 40, 60], [0.5, 1.5, 2.5, 4.5]],
             "to_corners")
        same(boxes.to_corners(np.zeros((0, 4))).shape, (0, 4), "to_corners of no boxes")

    def c22():
        boxes = importlib.import_module("boxes")
        b = np.array(W3_GT, dtype=float)
        same(boxes.iou((0, 1, 10, 11), b), [90 / 110, 0, 0, 0],
             "iou: a box moved down by 1 pixel (areas are width x height, with no +1)")
        same(boxes.iou((22, 0, 32, 10), b), [0, 80 / 120, 0, 0], "iou: a box moved right by 2 pixels")
        same(boxes.iou((65, 0, 75, 10), b), [0, 0, 0, 50 / 150], "iou: a box moved right by 5 pixels")
        same(boxes.iou((0, 0, 10, 10), [(0, 0, 10, 10)]), [1], "iou of a box with itself")
        same(boxes.iou((0, 0, 10, 10), [(10, 0, 20, 10), (0, 10, 10, 20)]), [0, 0], "iou of boxes sharing an edge")
        same(boxes.iou((0, 0, 10, 10), [(0, 20, 10, 30), (20, 20, 30, 30)]), [0, 0],
             "iou of boxes apart: an empty intersection must count 0 even when its width or height comes out negative")
        same(boxes.iou((2, 2, 4, 4), [(0, 0, 10, 10)]), [4 / 100], "iou of a box inside another")
        same(boxes.iou((5, 5, 5, 5), [(5, 5, 5, 5)]), [0], "iou of two boxes with zero area")
        same(boxes.iou((0, 0, 1, 1), np.zeros((0, 4))).shape, (0,), "iou with no boxes")

    def c23():
        nms = importlib.import_module("nms").nms
        same(nms(NMS_BOXES, NMS_SCORES, 0.5), [0, 2], "nms at 0.5 on a row of four boxes: the first and the third stay")
        same(nms(NMS_BOXES, NMS_SCORES, 0.2), [0, 3], "nms at 0.2: the third goes with the first (IoU 0.25), so the fourth stays")
        perm = [3, 1, 0, 2]
        same(nms([NMS_BOXES[k] for k in perm], [NMS_SCORES[k] for k in perm], 0.5), [2, 3],
             "nms must sort by score itself, and return indices into the given order")
        same(nms([(0, 0, 10, 10), (0, 0, 10, 20)], [0.9, 0.8], 0.5), [0, 1], "an IoU of exactly 0.5 is not above 0.5")
        same(nms([(0, 0, 10, 10), (0, 0, 10, 10)], [0.7, 0.7], 0.5), [0], "equal scores keep the given order")
        same(np.asarray(nms(np.zeros((0, 4)), [], 0.5)).shape, (0,), "nms of no boxes")
        rng = np.random.default_rng(2026)
        xy = rng.uniform(0, 100, (200, 2))
        wh = rng.uniform(5, 40, (200, 2))
        b = np.column_stack([xy, xy + wh])
        s = rng.uniform(0, 1, 200)
        import torch
        from torchvision.ops import nms as library_nms
        want = library_nms(torch.tensor(b), torch.tensor(s), 0.5).numpy()
        same(nms([(0, 0, 10, 10), (20, 0, 30, 10)], [0.2, 0.9], 0.5), [1, 0],
             "nms returns the kept indices in decreasing score, not in index order")
        same(nms(b, s, 0.5), want, "nms on 200 random boxes, against torchvision's own nms")

    def c31():
        m = importlib.import_module("matching").match
        got = m(W3_DET, W3_SCORES, [1] * 6, W3_GT, [1] * 4, 0.5)
        same(got, W3_CORRECT, "match on the worked case")
        perm = [4, 0, 5, 2, 1, 3]
        got = m([W3_DET[k] for k in perm], [W3_SCORES[k] for k in perm], [1] * 6, W3_GT, [1] * 4, 0.5)
        same(got, [W3_CORRECT[k] for k in perm], "match must sort by score itself and answer in the given order")
        got = m([(0, 0, 10, 10), (1, 0, 11, 10)], [0.9, 0.8], [1, 1], [(0, 0, 10, 10), (4, 0, 14, 10)], [1, 1], 0.5)
        same(got, [True, False], "a detection whose best box is taken is wrong, even if another box overlaps it "
                                 "by 0.538")
        got = m([(1, 0, 11, 10), (0, 0, 10, 10)], [0.6, 0.9], [1, 1], [(0, 0, 10, 10)], [1], 0.5)
        same(got, [False, True], "the more confident detection takes the box first, whatever the given order")
        got = m([(0, 0, 10, 10), (0, 0, 10, 10)], [0.7, 0.7], [1, 1], [(0, 0, 10, 10)], [1], 0.5)
        same(got, [True, False], "equal scores keep the given order")
        got = m([(0, 0, 10, 10), (-5, 0, 5, 10)], [0.9, 0.8], [1, 1], [(5, 0, 15, 10), (-5, 0, 5, 10)], [1, 1], 0.3)
        same(got, [True, True], "equal IoUs (1/3 with each box) go to the first-listed box, which leaves the second "
                                "box free for the second detection")
        got = m([(0, 0, 10, 10)], [0.9], [1], [(0, 0, 10, 20)], [1], 0.5)
        same(got, [False], "an IoU of exactly 0.5 is not above 0.5")
        same(m([(0, 1, 10, 11)], [0.9], [1], [(0, 0, 10, 10)], [1], 0.8), [True], "IoU 0.82 is correct at 0.8")
        same(m([(0, 1, 10, 11)], [0.9], [1], [(0, 0, 10, 10)], [1], 0.9), [False], "IoU 0.82 is wrong at 0.9")
        got = m([(0, 0, 10, 10), (0, 0, 10, 10)], [0.9, 0.8], [1, 2], [(0, 0, 10, 10)], [2], 0.5)
        same(got, [False, True], "a detection only matches boxes of its own image")
        same(np.asarray(m(np.zeros((0, 4)), [], [], W3_GT, [1] * 4, 0.5)).shape, (0,), "match with no detections")
        same(m([(0, 0, 10, 10), (5, 5, 9, 9)], [0.9, 0.8], [1, 1], np.zeros((0, 4)), [], 0.5), [False, False],
             "match with no true boxes of the class (a class can have detections and no boxes): every detection is wrong")

    def c32():
        metrics = importlib.import_module("metrics")
        p, r = metrics.precision_recall(W3_CORRECT, 4)
        same(p, W3_PRECISION, "precision on the worked case")
        same(r, W3_RECALL, "recall on the worked case")
        p, r = metrics.precision_recall([], 3)
        same(np.asarray(p).shape, (0,), "precision of an empty list")
        p, r = metrics.precision_recall([True] * 7, 20)
        if float(r[-1]) != 7 / 20:
            raise AssertionError(f"recall after 7 correct of 20 boxes is {float(r[-1])!r}, expected 7 / 20 = {7 / 20!r}: "
                                 "compute it as a division (count / n_gt). count * (1 / n_gt) differs in floating "
                                 "point, and AP's recall levels are sensitive to that")

    def c33():
        metrics = importlib.import_module("metrics")
        same(metrics.average_precision(W3_PRECISION, W3_RECALL), W3_AP,
             "AP on the README's worked case (precision made non-increasing from the right, then read at the 101 "
             "levels: a level takes the first position whose recall is at least the level)")
        same(metrics.average_precision([1, 1 / 2, 2 / 3], [1 / 2, 1 / 2, 1]), (51 + 50 * 2 / 3) / 101,
             "AP of TP, FP, TP with 2 boxes")
        same(metrics.average_precision([1.0], [1.0]), 1.0, "AP of one correct detection and one box")
        same(metrics.average_precision([0.0], [0.0]), 0.0, "AP of one wrong detection")
        same(metrics.average_precision([], []), 0.0, "AP of an empty list")
        p, r = metrics.precision_recall([True] * 7 + [False, True], 20)
        same(metrics.average_precision(p, r), (35 * 1 + 6 * 8 / 9) / 101,
             "AP with recall 7/20 = 0.35: in floating point it falls just short of the level 0.35000000000000003 "
             "in `levels`, so use the levels given in the code")
        same(metrics.average_precision([0, 1 / 2, 2 / 3], [0, 1 / 2, 1]), 2 / 3,
             "AP of FP, TP, TP with 2 boxes: precision is made non-increasing from the right before sampling")

    def c34():
        metrics = importlib.import_module("metrics")
        same(metrics.mean_ap({"a": 0.5, "b": 0.7}, {"a": 4, "b": 2}), 0.6, "mAP of two classes")
        same(metrics.mean_ap({"a": 0.5}, {"a": 4, "b": 2, "c": 0}), 0.25,
             "a class with boxes and no detections counts 0, a class with no boxes is left out")
        same(metrics.mean_ap({}, {"a": 0}), 0.0, "mAP with no boxes at all")

    def c35():
        metrics = importlib.import_module("metrics")
        matching = importlib.import_module("matching")
        same(np.asarray(metrics.THRESHOLDS), np.linspace(0.5, 0.95, 10), "THRESHOLDS must stay as given")
        per, mean = metrics.ap_over_thresholds(lambda t: 1.0 - t)
        same(per, 1.0 - np.linspace(0.5, 0.95, 10), "ap_over_thresholds: one mAP per threshold, in order")
        same(mean, 0.275, "ap_over_thresholds: their mean (the thresholds average 0.725)")

        def worked_case_map(t):
            c = matching.match(W3_DET, W3_SCORES, [1] * 6, W3_GT, [1] * 4, t)
            p, r = metrics.precision_recall(c, 4)
            return metrics.average_precision(p, r)

        per, mean = metrics.ap_over_thresholds(worked_case_map)
        same(per, [56 / 101] * 4 + [26 / 101] * 3 + [0] * 3,
             "the worked case at 0.50 to 0.95 (this uses your 3.1 to 3.3): 56/101 up to 0.65, 26/101 from 0.70 to "
             "0.80, then 0")
        same(mean, 302 / 1010, "COCO's AP of the worked case: (4 x 56 + 3 x 26) / 1010")

    def c41():
        kind = importlib.import_module("errors").error_kind
        box = (0, 0, 10, 10)
        none = np.zeros((0, 4))
        equal(kind(box, [(1, 0, 11, 10)], none), "duplicate", "best own-class IoU 0.82: a duplicate")
        equal(kind(box, [(5, 0, 15, 10)], none), "loc", "best own-class IoU 1/3: a localization error")
        equal(kind(box, [(7, 0, 17, 10)], none), "loc", "best own-class IoU 3/17 = 0.18 is above 0.1: loc")
        equal(kind(box, [(9, 0, 19, 10)], [(0, 0, 10, 10)]), "confused",
              "own-class IoU 1/19 is not above 0.1, another class's box at IoU 1: confused")
        equal(kind(box, none, [(20, 0, 30, 10), (5, 0, 15, 10)]), "confused",
              "the best of the other classes' boxes counts (IoU 1/3 with the second)")
        equal(kind(box, [(9, 0, 19, 10)], [(9, 0, 19, 10)]), "background",
              "everything at IoU 1/19, not above 0.1: background")
        equal(kind(box, none, none), "background", "no boxes at all in the image: background")
        equal(kind(box, [(0, 0, 10, 10), (5, 0, 15, 10)], [(0, 0, 10, 10)]), "duplicate",
              "the order: a duplicate before anything else")
        equal(kind(box, [(5, 0, 15, 10)], [(0, 0, 10, 10)]), "loc",
              "the order: a localization error before a confusion")
        equal(kind(box, [(0, 0, 10, 20)], none), "loc", "an own-class IoU of exactly 0.5 is not above 0.5: loc")

    def crowd():
        from _provided import evaluation

        class Tiny:
            class_names = {1: "person", 2: "dog"}
            boxes = {1: [(7, [10, 10, 20, 40])]}
            crowds = {1: [(7, [0, 0, 100, 100])]}
            raw = None

            def boxes_by_class(self):
                return {"person": 1, "dog": 0}

        dets = [{"image_id": 7, "category_id": 1, "bbox": [10, 10, 20, 40], "score": 0.9},
                {"image_id": 7, "category_id": 1, "bbox": [11, 10, 20, 40], "score": 0.8},
                {"image_id": 7, "category_id": 1, "bbox": [150, 150, 20, 40], "score": 0.7}]
        r = evaluation.evaluate(dets, Tiny(), 0.5)
        c = r["classes"]["person"]
        if not (c["correct"] == 1 and c["set_aside"] == 1):
            raise AssertionError(f"crowd order: expected 1 correct and 1 set aside, got {c['correct']} and "
                                 f"{c['set_aside']}")
        same(c["ap"], 1.0, "AP after the crowd step: correct, (set aside), wrong (this uses your 3.1 to 3.4)")
        return "a detection on a person box inside a crowd region stays correct"

    def pipeline():
        from _provided import data, detectors, evaluation
        from errors import KINDS
        with open(os.path.join(data.REFERENCE, "expected.json"), encoding="utf-8") as f:
            expected = json.load(f)
        subset = data.Subset(only=expected["image_ids"])
        lines = []
        for name, exp in expected["detectors"].items():
            with open(os.path.join(data.REFERENCE, f"sample_raw_{name}.json"), encoding="utf-8") as f:
                raw = json.load(f)
            resolved = evaluation.resolve(raw, detectors.OWN_NMS[name])
            equal(len(resolved), exp["resolved_count"], f"{name}: boxes kept by your NMS on the sample")
            for thr_key in ("0.5", "0.75"):
                r = evaluation.evaluate(resolved, subset, float(thr_key))
                for cname, ap in exp[thr_key]["classes"].items():
                    same(r["classes"][cname]["ap"], ap, f"{name} at IoU {thr_key}, class {cname}")
                same(r["map"], exp[thr_key]["map"], f"{name} at IoU {thr_key}, mAP")
            got = {k: 0 for k in KINDS}
            for k, _ in evaluation.breakdown(resolved, subset):
                got[k] += 1
            equal(got, exp["breakdown"], f"{name}: the error analysis on the sample")
            lines.append(detectors.label(name))
        return "every class's AP and the error analysis match ours on the 50-image sample (" + ", ".join(lines) + ")"

    check("setup", "the environment and the data", setup)
    check("1.1", "run_detector", c11)
    check("2.1", "to_corners", c21)
    check("2.2", "iou", c22)
    check("2.3", "nms", c23)
    check("3.1", "match", c31)
    check("3.2", "precision_recall", c32)
    check("3.3", "average_precision", c33)
    check("3.4", "mean_ap", c34)
    check("3.5", "ap_over_thresholds", c35)
    check("4.1", "error_kind", c41)
    check("crowd", "crowd step after your match", crowd)
    check("pipeline", "your NMS and scoring on a fixed sample", pipeline)
    return results


def main():
    for stream in (sys.stdout, sys.stderr):
        if hasattr(stream, "reconfigure"):
            stream.reconfigure(errors="backslashreplace")
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("selector", nargs="?", default="all",
                   choices=["all", "setup", *PARTS, "1.1", "2.1", "2.2", "2.3", "3.1", "3.2", "3.3", "3.4", "3.5",
                            "4.1", "crowd", "pipeline"])
    args = p.parse_args()
    results = run_checks(args.selector)
    for r in results:
        print(f"{r['status']:4} {r['question']:8} {r['name']}")
        if r.get("error") or r.get("details"):
            print("      " + (r.get("error") or r.get("details")))
    passed = sum(r["status"] == "PASS" for r in results)
    print(f"\n{passed}/{len(results)} checks passed.")
    return 0 if passed == len(results) else 1
