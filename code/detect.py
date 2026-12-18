"""Assignment 4, Section 1: run a pretrained detector (TODO 1.1)."""
from __future__ import annotations

import time

import torch
from PIL import Image


def run_detector(model, preprocess, images):
    """Run a detector on images and return its raw detections in COCO's format.

    Parameters
    ----------
    model : torchvision detection model
        Already built with its pinned weights and settings, in evaluation mode (`code/run.py` builds it).
    preprocess : function
        The weights' own transform: it turns a PIL image into the tensor the model expects.
    images : list of (image_id, path)
        The images to run, in order.

    Returns
    -------
    detections : list of dict
        One dict per box: {"image_id": int, "category_id": int, "bbox": [x, y, w, h], "score": float}.
        The model returns each box as corners (x1, y1, x2, y2): store it as the top-left corner, then the width
        and the height. Its labels are already COCO category ids: store them as they are.
    seconds : list of float
        For each image, the time of the model call alone, measured with `time.perf_counter()`.

    Open each image with `Image.open(path).convert("RGB")`, apply `preprocess`, and call the model on a list of
    one tensor: `model([x])[0]` is a dict with "boxes", "scores" and "labels". Run inside `torch.no_grad()`.
    """
    detections, seconds = [], []
    # STUDENT BEGIN 1.1
    device = next(model.parameters()).device
    on_gpu = device.type == "cuda"

    with torch.no_grad():
        for image_id, path in images:
            img = Image.open(path).convert("RGB")
            x = preprocess(img).to(device)           # loading and preprocessing are not timed


            if on_gpu:
               torch.cuda.synchronize()             # make sure the gpu is free before timing
            t0 = time.perf_counter()                # time the model call only
            out = model([x])[0]
            if on_gpu:
                torch.cuda.synchronize()             # wait for the gpu to finish
            seconds.append(time.perf_counter() - t0)

            boxes = out["boxes"].cpu().tolist()
            scores = out["scores"].cpu().tolist()
            labels = out["labels"].cpu().tolist()
            for (x1, y1, x2, y2), score, label in zip(boxes, scores, labels):
                detections.append({
                    "image_id": int(image_id),
                    "category_id": int(label),       # labels are already coco ids
                    "bbox": [x1, y1, x2 - x1, y2 - y1],  #  corners: (x1,y1,x2,y2) -> (x,y,w,h)
                    "score": float(score),
                })
    # STUDENT END 1.1
    return detections, seconds
