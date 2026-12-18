# Data in this pack

## COCO 2017 validation subset (`coco_subset/`)

- `instances_subset.json` holds the annotations of 500 images drawn with a fixed
  seed from the 4,952 annotated images of COCO 2017 val. Every annotation of each
  chosen image is kept, crowd regions included.
- The annotations belong to the COCO Consortium and are licensed under the
  Creative Commons Attribution 4.0 License (CC BY 4.0). Source: https://cocodataset.org
- The COCO Consortium does not own the copyright of the images. Each image keeps
  its own Flickr licence, named in its `license` field of `instances_subset.json`
  (the licence list is in the same file). Use of the images must follow the Flickr
  Terms of Use. `run.py fetch` downloads them from COCO's own server.
- Reference: T.-Y. Lin et al., "Microsoft COCO: Common Objects in Context", ECCV 2014.
  https://arxiv.org/abs/1405.0312

## Detections in `reference/`

- Raw detections of the three pretrained torchvision detectors (their own NMS off,
  scores above 0.1, stored to five decimals) on 50 of the 500 images, made by the course team for
  `check.py pipeline`, with the expected values, and SSDlite's detections on three
  images for check 1.1. They follow the same licence as the annotations.

## Models

- torchvision (BSD 3-Clause licence) downloads the detectors' weights from PyTorch's
  server on first use: `FasterRCNN_ResNet50_FPN_Weights.COCO_V1`,
  `RetinaNet_ResNet50_FPN_Weights.COCO_V1` and
  `SSDLite320_MobileNet_V3_Large_Weights.COCO_V1`. torchvision's documentation notes
  that pretrained weights may carry their own terms, derived from the data they were
  trained on. They are used here for study only, and this pack does not include them.
