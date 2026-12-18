# Assignment 4: How Good Is a Box?

Use the separately supplied handout for the questions and report requirements.
Run all commands below from this folder, which contains `code/` and `data/`.

## 1. Set up

Use Python 3.10 to 3.13. PyTorch no longer ships for Intel-based Macs, so on
one of those, work on a teammate's machine. Create an environment with
`python -m venv .venv` (`python3` on macOS or Linux), then activate it:

- Windows Command Prompt: `.venv\Scripts\activate`
- Windows PowerShell: `.venv\Scripts\Activate.ps1`. If PowerShell refuses to
  run scripts, first run `Set-ExecutionPolicy -Scope Process -ExecutionPolicy Bypass`.
  It applies to this window only. Then run the activation line again.
- Git Bash: `source .venv/Scripts/activate`
- macOS or Linux: `source .venv/bin/activate`

```bash
python -m pip install -r code/requirements.txt
python code/run.py fetch
python code/run.py preview
python code/check.py setup
```

`fetch` downloads the 500 images (about 84 MB) from COCO's server and verifies
each one. If the server does not answer, download `coco_subset_images.zip`
from the course drive and run `python code/run.py fetch --zip PATH_TO_ZIP`
(the folder it unzips to works too).
The three detectors' weights (about 320 MB) download from PyTorch's server on
their first use.
`preview` draws the true boxes of four images in `results/preview/`, and
`check.py setup` reports what is in place.

## 2. Complete the TODOs, section by section

| File | Your work |
|---|---|
| `code/detect.py` | Run a detector (1.1) |
| `code/boxes.py` | Box corners and IoU (2.1, 2.2) |
| `code/nms.py` | Non-maximum suppression (2.3) |
| `code/matching.py` | Correct or wrong (3.1) |
| `code/metrics.py` | Precision, recall, AP, mAP, AP over the thresholds (3.2 to 3.5) |
| `code/errors.py` | The kind of each mistake (4.1) |

Edit the regions between `# STUDENT BEGIN` and `# STUDENT END`. You may add small helpers in these files.
Their docstrings specify inputs and outputs. `_provided/` contains supplied
code and needs no changes.

Check one TODO as you go, for example `python code/check.py 2.3`, or a whole
section, for example `python code/check.py section2` for Section 2. `python code/check.py all` runs
every check. Unfinished TODOs show as TODO. Check 1.1 runs your `run_detector`
on three images, so pass it before the long run. Two more checks run your
functions together: `crowd` (Section 3) and `pipeline` (Section 4, on a fixed
sample of our raw detections). They pass once the functions they use do.

### What the supplied code does around your functions

- **Section 1.** Each detector is built with its own final NMS turned off, and keeps
  the boxes that score above 0.1. `run.py detect` caches them.
- **Section 2.** Your `nms` runs on each image and class at the model's own
  threshold (0.5, and 0.55 for SSDlite). Then the 100 most confident boxes of
  each image are kept.
- **Section 3.** Your `match` runs one class at a time. Afterwards, a wrong
  detection that lies inside a COCO crowd region of its class (a stand full of
  people, say) by at least the IoU threshold of its area (half of it, at IoU 0.5)
  is set aside: it counts as neither correct nor wrong. pycocotools is shown
  beside your numbers. Its matching rule differs from yours in small points: a
  detection whose best box is taken moves on to the next-best free box, and an
  IoU exactly at the threshold counts. Expect a gap below 0.001 in mAP.
- **Section 4.** For each class with N boxes, its N most confident detections are
  taken and the correct ones marked. Your `error_kind` labels the others. A true
  box is missed (`never_found.csv`) when no detection of its class has IoU above
  0.5 with it after NMS, at any score. Sizes go by box area (width x height):
  small below 32 x 32 pixels, medium below 96 x 96, and large from 96 x 96. `run.py sweep` resolves the detectors with your
  `nms` at thresholds from 0.1 to 0.9, and with none. It counts the duplicates
  left: wrong detections scoring at least 0.5 whose best box of their class has
  IoU above 0.5.

### A worked case (checks 3.1 to 3.3)

Four boxes of one class in one image, as corners: G1 = (0, 0, 10, 10),
G2 = (20, 0, 30, 10), G3 = (40, 0, 50, 10), G4 = (60, 0, 70, 10). Six
detections, ranked by score:

| Rank | Score | Detection | Best box, IoU | Verdict | Precision | Recall |
|---|---|---|---|---|---|---|
| 1 | 0.9 | (0, 1, 10, 11) | G1, 0.82 | correct | 1.00 | 0.25 |
| 2 | 0.8 | (1, 0, 11, 10) | G1, 0.82 | wrong, G1 taken | 0.50 | 0.25 |
| 3 | 0.7 | (80, 0, 90, 10) | none, 0 | wrong | 0.33 | 0.25 |
| 4 | 0.6 | (22, 0, 32, 10) | G2, 0.67 | correct | 0.50 | 0.50 |
| 5 | 0.5 | (40, 2, 50, 12) | G3, 0.67 | correct | 0.60 | 0.75 |
| 6 | 0.4 | (65, 0, 75, 10) | G4, 0.33 | wrong | 0.50 | 0.75 |

Made non-increasing, precision reads 1, 0.6, 0.6, 0.6, 0.6, 0.5. The 26 recall
levels from 0 to 0.25 take 1, the 50 from 0.26 to 0.75 take 0.6, and the other
25 take 0, so AP = (26 x 1 + 50 x 0.6 + 25 x 0) / 101 = 56/101 = 0.554.

## 3. Run the commands of each section

```bash
python code/run.py detect      # Section 1: 30 to 60 minutes on a laptop CPU, once
python code/run.py show        # Section 2
python code/run.py evaluate    # Section 3
python code/run.py errors      # Section 4
python code/run.py sweep       # Section 4
```

`detect` runs the three detectors with your `run_detector` and caches every box
in `results/detections/`. It prints its progress every 50 images. The commands
of Sections 2 to 4 use its results. It also measures the time per image, so let
it run alone, with no other heavy programs open. You can read Section 2 and its
docstrings in the meantime. With an NVIDIA GPU and a CUDA build of PyTorch (see
pytorch.org), add `--device cuda`.

For a short trial first, use `--max-images 20 --output results_quick`. It only
shows that `detect` works: the other commands read `results/`, not
`results_quick/`.

Tables are saved in `results/tables/`, figures in `results/figures/`, and
examples of each kind of mistake in `results/errors/`.

## On Google Colab or Kaggle

If your laptop is slow, you can run the assignment in a Colab or Kaggle notebook
with a GPU. Add `--device cuda` to `detect` and `bonus`. A GPU's times do not
compare with a CPU's, so report the GPU you used and run the bonus on the same
device.

## Optional bonus

```bash
python code/run.py bonus
```

It runs Faster R-CNN at two more input sizes on 200 of the images, 10 to 20
minutes on a laptop CPU.

## Submit

Submit `code/` and your PDF report as specified in the handout. Leave out
data, environments, caches, and the results folder. Dataset attribution is
in `data/DATA_LICENSES.md`. Keep it with any copy of the data.
