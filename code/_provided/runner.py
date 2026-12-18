"""Supplied: the commands of `python code/run.py`, in the order of the sections. No edits are needed here.

  fetch      download the 500 images (or take them from the course-drive zip)
  preview    draw the true boxes of four images (works before any TODO)
  detect     run the three detectors with your run_detector, NMS off, time them, cache the boxes   (Section 1)
  show       one image before and after your NMS, for the three detectors                          (Section 2)
  evaluate   resolve with your NMS, score with your functions, compare with pycocotools            (Section 3)
  errors     the lecture's error analysis (p152) with your error_kind, and the missed boxes        (Section 4)
  sweep      AP50 and duplicates as your NMS threshold changes                                     (Section 4)
  bonus      Faster R-CNN at input sizes 400 and 1000 on 200 images                                (Bonus)
"""
from __future__ import annotations

import argparse
import csv
import os
import random
import sys

import numpy as np

from . import data, detectors, evaluation

PREVIEW_IMAGES = [479126, 414795, 343218, 132116]
SHOW_IMAGE = 542856
SWEEP = (None, 0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9)
BONUS_SIZES = (400, 1000)
BONUS_IMAGES = 200
DISPLAY_SCORE = 0.5
COLOURS = {"correct": "#1F9E5A", "wrong": "#D1433F", "missed": "#F2B705", "crowd": "#8A8F98", "box": "#1F6FD1",
           "other": "#8A8F98"}


def _plt():
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    return plt


def _draw(ax, subset, image_id, title, layers, fontsize=6.5, linewidth=1.6):
    """layers: list of (corners (N, 4), colour, labels, dashed)."""
    from PIL import Image
    ax.imshow(Image.open(subset.path(image_id)).convert("RGB"))
    for corners, colour, labels, dashed in layers:
        for (x1, y1, x2, y2), text in zip(corners, labels):
            ax.add_patch(_plt().Rectangle((x1, y1), x2 - x1, y2 - y1, fill=False, edgecolor=colour,
                                          linewidth=linewidth, linestyle=(0, (4, 2)) if dashed else "-"))
            if text:
                ax.text(x1, y1 - 2, text, fontsize=fontsize, color="white", va="bottom",
                        bbox=dict(facecolor=colour, edgecolor="none", pad=1.0, alpha=0.9))
    ax.set_title(title, fontsize=9)
    ax.axis("off")


def _image_boxes(subset, image_id):
    boxes = [(c, b) for c, lst in subset.boxes.items() for i, b in lst if i == image_id]
    crowds = [(c, b) for c, lst in subset.crowds.items() for i, b in lst if i == image_id]
    return boxes, crowds


def _count(n, one, many):
    return f"{n} {one if n == 1 else many}"


def _xywh_to_corners_supplied(b):
    b = np.asarray(b, dtype=float).reshape(-1, 4)
    return np.column_stack([b[:, 0], b[:, 1], b[:, 0] + b[:, 2], b[:, 1] + b[:, 3]])


def _write_table(path, rows):
    with open(path, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        for r in rows:
            w.writerow({k: (f"{v:.4f}" if isinstance(v, float) else v) for k, v in r.items()})


# ----------------------------------------------------------------------------------------------------------- set up
def cmd_fetch(args):
    data.fetch(args.zip)


def cmd_preview(args):
    subset = data.Subset()
    data.require_images(subset, PREVIEW_IMAGES)
    plt = _plt()
    fig, axes = plt.subplots(2, 2, figsize=(11, 8.5))
    for ax, image_id in zip(axes.ravel(), PREVIEW_IMAGES):
        boxes, crowds = _image_boxes(subset, image_id)
        _draw(ax, subset, image_id, f"image {image_id}: {_count(len(boxes), 'box', 'boxes')}, "
                                    f"{_count(len(crowds), 'crowd region', 'crowd regions')}", [
            (_xywh_to_corners_supplied([b for _, b in boxes]), COLOURS["box"],
             [subset.class_names[c] for c, _ in boxes], False),
            (_xywh_to_corners_supplied([b for _, b in crowds]), COLOURS["crowd"],
             [subset.class_names[c] + " (crowd)" for c, _ in crowds], True)])
    fig.tight_layout()
    out = os.path.join(data.results_dir("preview"), "ground_truth.png")
    fig.savefig(out, dpi=130)
    print(f"Saved {out}")
    n = subset.boxes_by_class()
    print(f"The subset: {len(subset.image_ids)} images, {sum(n.values())} boxes in {sum(1 for v in n.values() if v)} "
          f"classes, {sum(len(v) for v in subset.crowds.values())} crowd regions.")


# ---------------------------------------------------------------------------------------------------------- Section 1
def _models(arg):
    return list(detectors.MODELS) if arg == "all" else [arg]


def _write_timing(results):
    rows = []
    for name in detectors.MODELS:
        path = detectors.cache_path(results, name)
        if os.path.exists(path):
            dets, t = detectors.load_cached(path)
            rows.append({"detector": t["label"], "median_seconds_per_image": t["median_seconds_per_image"],
                         "mean_seconds_per_image": t["mean_seconds_per_image"],
                         "device": t["device"], "threads": t["threads"], "images": t["images"],
                         "processor": t.get("processor", ""), "raw_boxes": len(dets), "torch": t["torch"]})
    if rows:
        tables = os.path.join(results, "tables")
        os.makedirs(tables, exist_ok=True)
        _write_table(os.path.join(tables, "timing.csv"), rows)
        print(f"Saved {os.path.join(tables, 'timing.csv')}")


def cmd_detect(args):
    subset = data.Subset()
    ids = subset.image_ids[: args.max_images] if args.max_images else subset.image_ids
    data.require_images(subset, ids)
    results = data.results_dir() if not args.output else os.path.abspath(args.output)
    os.makedirs(os.path.join(results, "detections"), exist_ok=True)
    if args.device == "cuda":
        import torch
        if not torch.cuda.is_available():
            raise SystemExit("No CUDA device is visible to PyTorch. Run with --device cpu.")
    for name in _models(args.model):
        path = detectors.cache_path(results, name)
        if os.path.exists(path) and not args.force:
            print(f"{detectors.label(name)}: cached in {path} (use --force to run again)")
            continue
        print(f"{detectors.label(name)} on {len(ids)} images ({args.device}, own NMS off, scores above "
              f"{detectors.RAW_SCORE})", flush=True)
        dets, timing = detectors.run(name, subset, ids, device=args.device, threads=args.threads)
        detectors.save(path, dets, timing)
        print(f"  {len(dets)} raw boxes, median {timing['median_seconds_per_image']:.3f} s per image "
              f"(over {timing['images'] - timing['warmup_images']} images after {timing['warmup_images']} "
              f"warm-up, {timing['threads']} threads). Saved {path}", flush=True)
    _write_timing(results)


def _load_raw(results=None, want=None):
    results = results or data.results_dir()
    out = {}
    for name in detectors.MODELS:
        if want and name not in want:
            continue
        path = detectors.cache_path(results, name)
        if os.path.exists(path):
            out[name] = detectors.load_cached(path)
            if out[name][1]["images"] != 500:
                print(f"Warning: {detectors.label(name)} was run on {out[name][1]['images']} images only. "
                      f"Run: python code/run.py detect --model {name} --force")
    if not out:
        raise SystemExit("No detections in results/detections yet. Run python code/run.py detect first. It saves "
                         "each detector's boxes as soon as that detector finishes.")
    missing = [detectors.label(n) for n in detectors.MODELS if n not in out and not (want and n not in want)]
    if missing:
        print(f"Note: {', '.join(missing)} not cached yet, so it is left out here. Run this again when detect is done.")
    return out


# ---------------------------------------------------------------------------------------------------------- Section 2
def cmd_show(args):
    from boxes import to_corners
    subset = data.Subset()
    raw = _load_raw()
    plt = _plt()
    fig, axes = plt.subplots(2, len(raw), figsize=(5.4 * len(raw), 8.4), squeeze=False)
    for c, (name, (dets, _)) in enumerate(raw.items()):
        mine = [d for d in dets if d["image_id"] == SHOW_IMAGE]
        resolved = evaluation.resolve(mine, detectors.OWN_NMS[name])
        for r, (title, ds) in enumerate((("before NMS", mine),
                                         (f"after NMS at {detectors.OWN_NMS[name]}", resolved))):
            ds = [d for d in ds if d["score"] >= DISPLAY_SCORE]
            _draw(axes[r, c], subset, SHOW_IMAGE,
                  f"{detectors.label(name)}, {title}: {_count(len(ds), 'box', 'boxes')} scoring 0.5 or more",
                  [(to_corners([d["bbox"] for d in ds]), COLOURS["box"], [""] * len(ds), False)], linewidth=1.0)
    fig.tight_layout()
    out = os.path.join(data.results_dir("figures"), "nms_before_after.png")
    fig.savefig(out, dpi=110)
    print(f"Saved {out} (boxes with score at least {DISPLAY_SCORE})")


def _duplicates(detections, subset):
    """Wrong detections scoring at least DISPLAY_SCORE whose best box of their class has IoU above 0.5."""
    from boxes import iou, to_corners
    n = 0
    for score, d in evaluation.wrong_detections(detections, subset):
        if score < DISPLAY_SCORE:
            break
        own = [b for i, b in subset.boxes.get(d["category_id"], []) if i == d["image_id"]]
        if own and np.max(iou(to_corners([d["bbox"]])[0], to_corners(own))) > 0.5:
            n += 1
    return n


def cmd_sweep(args):
    subset = data.Subset()
    raw = _load_raw()
    plt = _plt()
    rows, curves = [], {}
    for name, (dets, _) in raw.items():
        curves[name] = []
        for t in SWEEP:
            resolved = evaluation.resolve(dets, t)
            ap50 = evaluation.evaluate(resolved, subset, 0.5)["map"]
            dup = _duplicates(resolved, subset)
            curves[name].append((ap50, dup))
            rows.append({"detector": detectors.label(name), "nms_threshold": "none" if t is None else f"{t:.1f}",
                         "your_ap50": ap50, "duplicates_scoring_0.5": dup, "boxes_kept": len(resolved)})
            print(f"  {detectors.label(name):12} NMS {'none' if t is None else f'{t:.1f}':>4}: AP50 {ap50:.4f}, "
                  f"duplicates {dup}", flush=True)
    out = os.path.join(data.results_dir("tables"), "nms_sweep.csv")
    _write_table(out, rows)
    fig, axes = plt.subplots(1, 2, figsize=(11, 4))
    xs = list(range(len(SWEEP)))
    for name, c in curves.items():
        axes[0].plot(xs, [a for a, _ in c], marker="o", markersize=4, label=detectors.label(name))
        axes[1].plot(xs, [d for _, d in c], marker="o", markersize=4, label=detectors.label(name))
    for ax in axes:
        ax.set_xticks(xs)
        ax.set_xticklabels(["none" if t is None else f"{t:.1f}" for t in SWEEP])
        ax.set_xlabel("NMS threshold")
        ax.grid(alpha=0.3)
        ax.legend(fontsize=8)
    axes[0].set_ylabel("AP50")
    axes[0].set_ylim(0, None)
    axes[1].set_ylabel(f"duplicates scoring at least {DISPLAY_SCORE}")
    axes[1].set_yscale("symlog", linthresh=1)
    axes[1].set_ylim(0, None)
    fig.tight_layout()
    fig.savefig(os.path.join(data.results_dir("figures"), "nms_sweep.png"), dpi=150)
    print(f"Saved {out} and {os.path.join(data.results_dir('figures'), 'nms_sweep.png')}")


# ---------------------------------------------------------------------------------------------------------- Section 3
def _resolved(raw):
    return {name: evaluation.resolve(dets, detectors.OWN_NMS[name]) for name, (dets, _) in raw.items()}


def cmd_evaluate(args):
    from metrics import THRESHOLDS, ap_over_thresholds
    subset = data.Subset()
    raw = _load_raw()
    resolved = _resolved(raw)
    rows, by_t = [], {}
    for name, dets in resolved.items():
        timing = raw[name][1]
        per, mean = ap_over_thresholds(lambda t: evaluation.evaluate(dets, subset, t)["map"])
        per = np.asarray(per, dtype=float)
        coco = evaluation.pycoco(dets, subset, 0.5)
        by_t[name] = per
        rows.append({"detector": detectors.label(name), "your_ap50": float(per[0]), "pycocotools_ap50": coco["AP50"],
                     "your_ap_50_95": float(mean), "pycocotools_ap_50_95": coco["AP"],
                     "seconds_per_image": timing["median_seconds_per_image"], "device": timing["device"],
                     "threads": timing["threads"]})
    tables, figures = data.results_dir("tables"), data.results_dir("figures")
    _write_table(os.path.join(tables, "evaluation.csv"), rows)
    _write_table(os.path.join(tables, "ap_by_threshold.csv"),
                 [{"threshold": f"{t:.2f}", **{detectors.label(n): float(c[k]) for n, c in by_t.items()}}
                  for k, t in enumerate(THRESHOLDS)])
    print(f"{'Detector':14} {'AP50':>7} {'(pycocotools)':>14} {'AP 0.50:0.95':>13} {'(pycocotools)':>14} "
          f"{'median s/image':>15}")
    for r in rows:
        print(f"{r['detector']:14} {r['your_ap50']:7.4f} {r['pycocotools_ap50']:14.4f} {r['your_ap_50_95']:13.4f} "
              f"{r['pycocotools_ap_50_95']:14.4f} {r['seconds_per_image']:15.3f}")
    plt = _plt()
    fig, ax = plt.subplots(figsize=(6, 4.2))
    xmax = max(r["seconds_per_image"] for r in rows)
    for k, r in enumerate(rows):
        x, y = r["seconds_per_image"], r["your_ap50"] * 100
        near = [q for q in rows[:k] if abs(q["seconds_per_image"] - x) < 0.15 * xmax
                and abs(q["your_ap50"] * 100 - y) < 8]
        ax.scatter(x, y, s=40)
        ax.annotate(r["detector"], (x, y), textcoords="offset points", xytext=(6, -12 if near else 4), fontsize=9)
    ax.set_xlim(0, 1.2 * xmax)
    ax.set_ylim(0, 100)
    ax.set_xlabel(f"median time per image (seconds, {rows[0]['device']}, {rows[0]['threads']} threads)")
    ax.set_ylabel("AP50 (%)")
    ax.grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(os.path.join(figures, "speed_accuracy.png"), dpi=150)
    fig, ax = plt.subplots(figsize=(6, 4.2))
    for name, per in by_t.items():
        ax.plot(THRESHOLDS, per, marker="o", markersize=4, label=detectors.label(name))
    ax.set_xticks(THRESHOLDS)
    ax.set_xticklabels([f"{t:.2f}" for t in THRESHOLDS], fontsize=8)
    ax.set_xlabel("IoU threshold")
    ax.set_ylabel("mAP")
    ax.set_ylim(0, None)
    ax.grid(alpha=0.3)
    ax.legend(fontsize=9)
    fig.tight_layout()
    fig.savefig(os.path.join(figures, "ap_by_threshold.png"), dpi=150)
    print(f"Saved evaluation.csv and ap_by_threshold.csv in {tables}, and speed_accuracy.png and ap_by_threshold.png "
          f"in {figures}")


# ---------------------------------------------------------------------------------------------------------- Section 4
def _crop(ax, subset, d, kind, own, others):
    from PIL import Image
    from boxes import to_corners
    img = Image.open(subset.path(d["image_id"])).convert("RGB")
    box = to_corners([d["bbox"]])[0]
    x1, y1, x2, y2 = box
    for b in own + others:
        c = to_corners([b])[0]
        if c[0] < x2 + 60 and c[2] > x1 - 60 and c[1] < y2 + 60 and c[3] > y1 - 60:
            x1, y1, x2, y2 = min(x1, c[0]), min(y1, c[1]), max(x2, c[2]), max(y2, c[3])
    pad = 0.15 * max(x2 - x1, y2 - y1) + 10
    ax.imshow(img)
    ax.set_xlim(max(0, x1 - pad), min(img.width, x2 + pad))
    ax.set_ylim(min(img.height, y2 + pad), max(0, y1 - pad))
    plt = _plt()
    for b, colour, width, dash in ([(b, COLOURS["other"], 1.2, (2, 2)) for b in others] +
                                   [(b, COLOURS["missed"], 1.8, (4, 2)) for b in own]):
        c = to_corners([b])[0]
        ax.add_patch(plt.Rectangle((c[0], c[1]), c[2] - c[0], c[3] - c[1], fill=False, edgecolor=colour,
                                   linewidth=width, linestyle=(0, dash)))
    ax.add_patch(plt.Rectangle((box[0], box[1]), box[2] - box[0], box[3] - box[1], fill=False,
                               edgecolor=COLOURS["wrong"], linewidth=2.0))
    ax.set_title(f"{kind}: {subset.class_names[d['category_id']]} {d['score']:.2f}\nimage {d['image_id']}", fontsize=8)
    ax.axis("off")


def cmd_errors(args):
    from errors import KINDS
    subset = data.Subset()
    raw = _load_raw()
    resolved = _resolved(raw)
    plt = _plt()
    by_image = {}
    for cid, lst in subset.boxes.items():
        for image_id, b in lst:
            by_image.setdefault(image_id, []).append((cid, b))
    rows, nf_rows, shares = [], [], {}
    for name, dets in resolved.items():
        labelled = evaluation.breakdown(dets, subset)
        tally = {k: sum(1 for kind, _ in labelled if kind == k) for k in KINDS}
        total = sum(tally.values())
        shares[name] = {k: tally[k] / total for k in KINDS}
        rows.append({"detector": detectors.label(name), "detections": total,
                     **{f"{k}_share": shares[name][k] for k in KINDS}})
        nf = evaluation.never_found(dets, subset)
        nf_rows.append({"detector": detectors.label(name),
                        **{f"{s}_never_found": nf[s][0] / nf[s][1] for s in ("small", "medium", "large")},
                        **{f"{s}_boxes": nf[s][1] for s in ("small", "medium", "large")}})
        folder = data.results_dir("errors", name)
        for kind in KINDS[1:]:
            examples, seen = [], set()
            for d in sorted((d for k, d in labelled if k == kind), key=lambda d: -d["score"]):
                if d["image_id"] not in seen and len(examples) < 6:     # the most confident, one per image
                    examples.append(d)
                    seen.add(d["image_id"])
            if not examples:
                continue
            fig, axes = plt.subplots(1, len(examples), figsize=(2.6 * len(examples), 2.8), squeeze=False)
            for ax, d in zip(axes[0], examples):
                boxes = by_image.get(d["image_id"], [])
                _crop(ax, subset, d, kind, [b for c, b in boxes if c == d["category_id"]],
                      [b for c, b in boxes if c != d["category_id"]])
            fig.tight_layout()
            fig.savefig(os.path.join(folder, f"{kind}.png"), dpi=130, bbox_inches="tight", pad_inches=0.05)
            plt.close(fig)
    tables = data.results_dir("tables")
    _write_table(os.path.join(tables, "error_analysis.csv"), rows)
    _write_table(os.path.join(tables, "never_found.csv"), nf_rows)
    colours = {"correct": "#1F9E5A", "duplicate": "#8C6BB1", "loc": "#F2B705", "confused": "#D1433F",
               "background": "#5F6873"}
    fig, ax = plt.subplots(figsize=(7, 2.6))
    names = list(shares)
    for r, name in enumerate(names):
        left = 0.0
        for k in KINDS:
            w = 100 * shares[name][k]
            ax.barh(r, w, left=left, color=colours[k], edgecolor="white", label=k if r == 0 else None)
            if w >= 4:
                ax.text(left + w / 2, r, f"{w:.0f}", ha="center", va="center", fontsize=8, color="white")
            left += w
    ax.set_yticks(range(len(names)))
    ax.set_yticklabels([detectors.label(n) for n in names])
    ax.invert_yaxis()
    ax.set_xlim(0, 100)
    ax.set_xlabel("share of each class's top N detections (%), N = its number of boxes")
    ax.legend(ncol=6, fontsize=7, loc="upper center", bbox_to_anchor=(0.5, 1.3), frameon=False)
    fig.tight_layout()
    fig.savefig(os.path.join(data.results_dir("figures"), "error_analysis.png"), dpi=150)
    print("The lecture's error analysis (p152): each class's top N detections, N = its number of boxes (%):")
    print(f"{'Detector':14}" + "".join(f"{k:>12}" for k in KINDS))
    for r in rows:
        print(f"{r['detector']:14}" + "".join(f"{100 * r[f'{k}_share']:12.1f}" for k in KINDS))
    print("Boxes never found at any score, by box size:")
    for r in nf_rows:
        print(f"{r['detector']:14}" + "".join(f"  {s} {r[f'{s}_never_found']:.1%} of {r[f'{s}_boxes']}"
                                              for s in ("small", "medium", "large")))
    print(f"Saved error_analysis.csv and never_found.csv in {tables}, error_analysis.png, and examples of each kind "
          f"in {data.results_dir('errors')} (red: the detection; yellow dashed: boxes of its class; grey dashed: "
          f"boxes of other classes)")


# ----------------------------------------------------------------------------------------------------------- Bonus
def cmd_bonus(args):
    subset = data.Subset()
    ids = sorted(random.Random(2026).sample(subset.image_ids, BONUS_IMAGES))
    sub200 = data.Subset(only=ids)
    data.require_images(subset, ids)
    base = data.results_dir("bonus")
    raw = _load_raw(want=("faster_rcnn",))
    runs = {}
    for size in BONUS_SIZES:
        path = os.path.join(base, f"faster_rcnn_{size}.json")
        if os.path.exists(path) and not args.force:
            runs[size] = detectors.load_cached(path)
            continue
        print(f"Faster R-CNN at input size {size} on {len(ids)} images", flush=True)
        dets, timing = detectors.run("faster_rcnn", subset, ids, device=args.device, threads=args.threads,
                                     min_size=size, max_size=int(round(1333 * size / 800)))
        detectors.save(path, dets, timing)
        runs[size] = (dets, timing)
    dets800, t800 = raw["faster_rcnn"]
    keep = set(ids)
    runs[800] = ([d for d in dets800 if d["image_id"] in keep], t800)
    rows = []
    for size in sorted(runs):
        dets, timing = runs[size]
        resolved = evaluation.resolve(dets, detectors.OWN_NMS["faster_rcnn"])
        nf = evaluation.never_found(resolved, sub200)
        rows.append({"input_size": size,
                     **{f"{s}_never_found": nf[s][0] / nf[s][1] for s in ("small", "medium", "large")},
                     "small_boxes": nf["small"][1], "your_ap50": evaluation.evaluate(resolved, sub200, 0.5)["map"],
                     "seconds_per_image": timing["median_seconds_per_image"],
                     "minutes_for_200_images": timing["mean_seconds_per_image"] * len(ids) / 60})
    out = os.path.join(data.results_dir("tables"), "bonus_input_size.csv")
    _write_table(out, rows)
    print(f"{'input':>6} {'small never found':>18} {'medium':>8} {'large':>8} {'AP50':>7} {'median s/image':>15}")
    for r in rows:
        print(f"{r['input_size']:6d} {r['small_never_found']:18.1%} {r['medium_never_found']:8.1%} "
              f"{r['large_never_found']:8.1%} {r['your_ap50']:7.3f} {r['seconds_per_image']:15.2f}")
    plt = _plt()
    fig, (ax, ax2) = plt.subplots(1, 2, figsize=(10, 3.8))
    sizes = [r["input_size"] for r in rows]
    for s, mark in (("small", "o"), ("medium", "s"), ("large", "^")):
        ax.plot(sizes, [100 * r[f"{s}_never_found"] for r in rows], marker=mark, label=s)
    ax.set_ylabel("boxes never found (%)")
    ax.legend(title="box size", fontsize=8)
    ax2.plot(sizes, [r["seconds_per_image"] for r in rows], marker="o", color="#5F6873")
    ax2.set_ylabel("median seconds per image")
    for a in (ax, ax2):
        a.set_xlabel("input size (shorter side, pixels)")
        a.set_xticks(sizes)
        a.set_ylim(0, None)
        a.grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(os.path.join(data.results_dir("figures"), "bonus_input_size.png"), dpi=150)
    print(f"Saved {out} and bonus_input_size.png. The 800 row is your Section 1 run: its detections on the same 200 "
          f"images, its time over all 500.")


def main(argv=None):
    for stream in (sys.stdout, sys.stderr):
        if hasattr(stream, "reconfigure"):
            stream.reconfigure(errors="backslashreplace")
    sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = p.add_subparsers(dest="command", required=True)
    s = sub.add_parser("fetch", description="Download the 500 images from COCO's server and verify each one.")
    s.add_argument("--zip", help="the image zip from the course drive (or the folder it unzips to), "
                                 "if COCO's server is down")
    sub.add_parser("preview", description="Draw the true boxes of four images. It works before any TODO.")
    s = sub.add_parser("detect", description="Section 1: run the three detectors with your run_detector, their own "
                                             "NMS off, time them and save their boxes in results/detections.")
    s.add_argument("--model", default="all", choices=["all", *detectors.MODELS])
    s.add_argument("--device", default="cpu", choices=["cpu", "cuda"])
    s.add_argument("--threads", type=int, default=None, help="CPU threads (default: PyTorch's choice)")
    s.add_argument("--max-images", type=int, default=None, help="a short trial on the first N images")
    s.add_argument("--output", default=None, help="a separate results folder, for trials")
    s.add_argument("--force", action="store_true", help="run again even if the detections are cached")
    sub.add_parser("show", description="Section 2: one image before and after your NMS, for the three detectors.")
    sub.add_parser("evaluate", description="Section 3: resolve the detections with your NMS, score them with your "
                                           "functions and compare with pycocotools.")
    sub.add_parser("errors", description="Section 4: the lecture's error analysis with your error_kind, and the "
                                         "true boxes that no detection finds, by size.")
    sub.add_parser("sweep", description="Section 4: AP50 and duplicates as your NMS threshold changes.")
    s = sub.add_parser("bonus", description="Bonus: Faster R-CNN at input sizes 400 and 1000 on 200 of the images.")
    s.add_argument("--device", default="cpu", choices=["cpu", "cuda"],
                   help="use the device of your Section 1 run, so that the times compare")
    s.add_argument("--threads", type=int, default=None, help="CPU threads (default: PyTorch's choice)")
    s.add_argument("--force", action="store_true", help="run again even if the bonus detections are cached")
    args = p.parse_args(argv)
    {"fetch": cmd_fetch, "preview": cmd_preview, "detect": cmd_detect, "show": cmd_show, "sweep": cmd_sweep,
     "evaluate": cmd_evaluate, "errors": cmd_errors, "bonus": cmd_bonus}[args.command](args)
