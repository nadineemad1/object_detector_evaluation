"""Supplied: the COCO subset, its images and the result folders."""
from __future__ import annotations

import collections
import hashlib
import json
import os
import time
import urllib.request
import zipfile

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
DATA = os.path.join(ROOT, "data", "coco_subset")
IMAGES = os.path.join(DATA, "images")
REFERENCE = os.path.join(ROOT, "data", "reference")
RESULTS = os.path.join(ROOT, "results")


class Subset:
    """The 500 COCO val2017 images, their boxes and crowd regions, and the 80 class names."""

    def __init__(self, only=None):
        with open(os.path.join(DATA, "instances_subset.json"), encoding="utf-8") as f:
            d = json.load(f)
        if only is not None:
            keep = set(only)
            d = dict(d, images=[im for im in d["images"] if im["id"] in keep],
                     annotations=[a for a in d["annotations"] if a["image_id"] in keep])
        self.images = {im["id"]: im for im in d["images"]}
        self.image_ids = sorted(self.images)
        self.class_names = {c["id"]: c["name"] for c in d["categories"]}
        self.boxes = collections.defaultdict(list)    # for each class id: [(image id, (x, y, w, h))], ordinary boxes
        self.crowds = collections.defaultdict(list)   # for each class id: [(image id, (x, y, w, h))], crowd regions
        for a in d["annotations"]:
            (self.crowds if a["iscrowd"] else self.boxes)[a["category_id"]].append((a["image_id"], a["bbox"]))
        self.raw = d

    def boxes_by_class(self):
        """The number of ordinary boxes of each class, by class name (0 when absent)."""
        return {self.class_names[c]: len(self.boxes.get(c, [])) for c in self.class_names}

    def path(self, image_id):
        return os.path.join(IMAGES, self.images[image_id]["file_name"])


def _sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def fetch(zip_path=None):
    """Download the 500 images from COCO's server (or take them from a zip) and verify each one."""
    with open(os.path.join(DATA, "images_manifest.json"), encoding="utf-8") as f:
        manifest = json.load(f)["images"]
    subset = Subset()
    urls = {im["file_name"]: im["coco_url"] for im in subset.images.values()}
    os.makedirs(IMAGES, exist_ok=True)
    archive, names = None, {}
    if zip_path:
        if os.path.isdir(zip_path):          # the zip already unpacked: some browsers unzip what they download
            names = {f: os.path.join(r, f) for r, _, fs in os.walk(zip_path) for f in fs}
        elif not os.path.isfile(zip_path):
            raise SystemExit(f"No file or folder at {zip_path}")
        else:
            try:
                archive = zipfile.ZipFile(zip_path)
            except zipfile.BadZipFile:
                raise SystemExit(f"{zip_path} is not a zip file. Download it again from the course drive.")
            names = {os.path.basename(n): n for n in archive.namelist()}
    done = fetched = 0
    t0 = time.time()
    for m in manifest:
        path = os.path.join(IMAGES, m["file_name"])
        if os.path.exists(path) and _sha256(path) == m["sha256"]:
            done += 1
            continue
        if zip_path:
            if m["file_name"] not in names:
                raise SystemExit(f"{m['file_name']} is not in {zip_path}")
            source = archive.open(names[m["file_name"]]) if archive else open(names[m["file_name"]], "rb")
            with source as src, open(path, "wb") as dst:
                dst.write(src.read())
        else:
            for attempt in range(4):
                try:
                    urllib.request.urlretrieve(urls[m["file_name"]], path)
                    break
                except OSError as e:
                    print(f"  retrying {m['file_name']}: {e}")
                    time.sleep(2 + 3 * attempt)
            else:
                raise SystemExit("COCO's server did not answer. Use the zip from the course drive:\n"
                                 "  python code/run.py fetch --zip PATH_TO_ZIP")
        if _sha256(path) != m["sha256"]:
            os.remove(path)
            raise SystemExit(f"{m['file_name']} does not match its checksum. Run fetch again.")
        fetched += 1
        if fetched % 50 == 0:
            print(f"  {done + fetched} of {len(manifest)} images ({time.time() - t0:.0f} s)")
    print(f"All {len(manifest)} images are in data/coco_subset/images ({done} were already there).")


# the three weight files torchvision downloads on first use (check.py setup counts them)
WEIGHT_FILES = ("fasterrcnn_resnet50_fpn_coco-258fb6c6.pth", "retinanet_resnet50_fpn_coco-eeacb38b.pth",
                "ssdlite320_mobilenet_v3_large_coco-a79551df.pth")


def require_images(subset, image_ids):
    missing = [i for i in image_ids if not os.path.exists(subset.path(i))]
    if missing:
        raise SystemExit(f"{len(missing)} images are missing. Run: python code/run.py fetch")


def results_dir(*parts):
    path = os.path.join(RESULTS, *parts)
    os.makedirs(path, exist_ok=True)
    return path
