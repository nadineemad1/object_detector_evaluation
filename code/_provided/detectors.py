"""Supplied: the three pretrained detectors, built with their own NMS turned off, run by your `run_detector`."""
from __future__ import annotations

import json
import os
import platform

import numpy as np

RAW_SCORE = 0.1          # keep boxes scoring above this (torchvision's test is >). At 0.05, RetinaNet returns about 2,000 per image.
OWN_NMS = {"faster_rcnn": 0.5, "retinanet": 0.5, "ssdlite": 0.55}     # each model's own NMS threshold
MODELS = {
    # name: (label, builder, weights, settings: score cut, no practical cap, and NMS off (no IoU exceeds 1.0))
    "faster_rcnn": ("Faster R-CNN", "fasterrcnn_resnet50_fpn", "FasterRCNN_ResNet50_FPN_Weights",
                    {"box_score_thresh": RAW_SCORE, "box_detections_per_img": 20000, "box_nms_thresh": 1.0}),
    "retinanet": ("RetinaNet", "retinanet_resnet50_fpn", "RetinaNet_ResNet50_FPN_Weights",
                  {"score_thresh": RAW_SCORE, "detections_per_img": 20000, "nms_thresh": 1.0}),
    "ssdlite": ("SSDlite", "ssdlite320_mobilenet_v3_large", "SSDLite320_MobileNet_V3_Large_Weights",
                {"score_thresh": RAW_SCORE, "detections_per_img": 20000, "nms_thresh": 1.0}),
}
WARMUP = 2


def label(name):
    return MODELS[name][0]


def load(name, device="cpu", **extra):
    """Build a detector with its pinned COCO_V1 weights (torchvision downloads them on first use)."""
    import torchvision.models.detection as det
    _, builder, weights_name, settings = MODELS[name]
    weights = getattr(det, weights_name).COCO_V1
    model = getattr(det, builder)(weights=weights, **settings, **extra).eval().to(device)
    return model, weights.transforms(), weights


def run(name, subset, image_ids, device="cpu", threads=None, **extra):
    """Build one detector and run your `run_detector` on the images. Returns (detections, timing record)."""
    import torch
    import torchvision
    from detect import run_detector
    if threads:
        torch.set_num_threads(int(threads))
    model, preprocess, weights = load(name, device, **extra)
    categories = weights.meta["categories"]           # index = COCO category id, "N/A" for unused ids
    for cid, cname in subset.class_names.items():
        assert categories[cid] == cname, (cid, cname, categories[cid])
    if device == "cuda":
        model = _CudaTimed(model)
    detections, seconds = run_detector(model, preprocess, _Progress((i, subset.path(i)) for i in image_ids))
    seconds = list(seconds)
    if len(seconds) != len(image_ids):
        raise SystemExit(f"run_detector returned {len(seconds)} times for {len(image_ids)} images")
    timed = seconds[WARMUP:] if len(seconds) > WARMUP else seconds
    for d in detections:                                  # the cache stores 2 decimals, as COCO's results files do
        d["bbox"] = [round(float(v), 2) for v in d["bbox"]]
        d["score"] = round(float(d["score"]), 5)
        d["image_id"], d["category_id"] = int(d["image_id"]), int(d["category_id"])
    timing = {"model": name, "label": label(name), "device": device, "threads": torch.get_num_threads(),
              "images": len(image_ids), "warmup_images": min(WARMUP, len(seconds)), "raw_score": RAW_SCORE,
              "mean_seconds_per_image": float(np.mean(timed)), "median_seconds_per_image": float(np.median(timed)),
              "torch": torch.__version__, "torchvision": torchvision.__version__,
              "processor": _processor(device), **{k: v for k, v in extra.items()}}
    return detections, timing


def _processor(device):
    """The GPU's name, or what the system reports for the CPU (look up its marketing name if this is a model code)."""
    import torch
    if device == "cuda":
        return torch.cuda.get_device_name(0)
    return platform.processor() or platform.machine()


class _Progress(list):
    """The list of images, printing a progress line every 50 images as your run_detector goes through it."""

    def __iter__(self):
        import time
        start = time.perf_counter()
        for n, item in enumerate(list.__iter__(self), 1):
            yield item
            if n % 50 == 0 and len(self) > 50:
                print(f"  {n} of {len(self)} images, {time.perf_counter() - start:.0f} s", flush=True)


class _CudaTimed:
    """On a GPU, wait for the model to finish inside the call, so that your timer measures the model."""

    def __init__(self, model):
        self.model = model

    def __getattr__(self, name):          # model.eval(), model.parameters() and the rest reach the model itself
        return getattr(self.model, name)

    def __call__(self, x):
        import torch
        x = [t.to("cuda") for t in x]
        out = self.model(x)
        torch.cuda.synchronize()
        return [{k: v.cpu() for k, v in o.items()} for o in out]


def save(path, detections, timing):
    tmp = path + ".tmp"                   # written whole, then renamed: an interrupted save leaves no broken cache
    with open(tmp, "w", encoding="utf-8") as f:
        json.dump({"timing": timing, "detections": detections}, f, separators=(",", ":"))
    os.replace(tmp, path)


def load_cached(path):
    with open(path, encoding="utf-8") as f:
        d = json.load(f)
    return d["detections"], d["timing"]


def cache_path(results, name):
    return os.path.join(results, "detections", f"{name}.json")
