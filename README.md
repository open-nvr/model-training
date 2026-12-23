# OpenNVR model training

The jobs, tools and measured results behind [OpenNVR](https://github.com/open-nvr/open-nvr)'s task-specific detection models:

- **Aerial**: people, vehicles and boats seen from a drone or a mast (10 classes).
- **ROV**: litter, animals and ROV parts on the seabed (40 classes).

Every number here was produced by a job in `jobs/`, and its log and result files are in `results/` under the same name. Nothing was edited by hand afterwards, including the runs that failed.

## Results

All models take a 1280 pixel input. Scores are AP50 / AP50-95 from `tools/eval_onnx.py`, which runs every model through the same NMS and the same pycocotools scoring. Numbers from other scorers (Ultralytics' own, for one) are not comparable with these.

### Aerial

Trained on SeaDronesSee and UAV-OBB, merged into one set of class names.

| Model | Licence | Validation (1,765 images) | Test (16 images) | ONNX |
| --- | --- | --- | --- | --- |
| YOLO26n | AGPL-3.0 | 0.816 / 0.567 | 0.854 / 0.657 | 10 MB |
| YOLOX-s | AGPL-3.0-or-later | 0.836 / 0.568 | 0.865 / 0.640 | 36 MB |
| YOLOX-m | AGPL-3.0-or-later | 0.847 / 0.583 | 0.871 / 0.655 | 101 MB |

### ROV

Trained on the SeaClear Marine Debris Dataset.

| Model | Licence | Validation (862 images) | Test (856 images) | ONNX |
| --- | --- | --- | --- | --- |
| YOLO26n | AGPL-3.0 | 0.471 / 0.323 | 0.307 / 0.216 | 10 MB |
| YOLOX-s | AGPL-3.0-or-later | 0.490 / 0.328 | 0.413 / 0.278 | 36 MB |
| YOLOX-m | AGPL-3.0-or-later | 0.510 / 0.358 | 0.429 / 0.308 | 101 MB |

### How far to trust these numbers

- UAV-OBB's images are frames of a few videos, so its validation frames resemble its training frames. Expect lower scores on footage the model has never seen.
- The aerial test split has 16 images and covers five of the ten classes.
- Aerial two-wheelers (AP50 about 0.65) and life-saving gear (0.47 to 0.63, found about half the time or less) are weak in every model.
- In the ROV validation split, 8 of the 40 classes have no boxes at all and 8 more have fewer than ten. Plastic bags and nets stay weak in all three models.
- The ROV YOLO26n was trained on a slightly different split (see `tools/seaclear2yolo.py`), so its scores here are not strictly like for like.
- Per-class figures and a confidence sweep for every model are in the `eval-*.json` files.

## Where the models are

| Model | File |
| --- | --- |
| Aerial YOLO26n | `results/040-export-onnx/aerial-26n-1280.onnx`, also released as [aerial-detection-v1.0.0](https://github.com/open-nvr/ai-adapter/releases/tag/aerial-detection-v1.0.0) |
| Aerial YOLOX-s | `results/078-yolox-s-aerial/aerial-yolox-s-1280.onnx`, also released as [aerial-detection-v1.1.0](https://github.com/open-nvr/ai-adapter/releases/tag/aerial-detection-v1.1.0) |
| Aerial YOLOX-m | [yolox-m-2026-12 release](https://github.com/open-nvr/model-training/releases/tag/yolox-m-2026-12) (too large for the repository) |
| ROV YOLO26n | `results/062a-rov-seaclear-train/rov-seaclear-26n-1280.onnx` |
| ROV YOLOX-s | `results/083-rov-simplify/rov-yolox-s-1280-sim.onnx` |
| ROV YOLOX-m | [yolox-m-2026-12 release](https://github.com/open-nvr/model-training/releases/tag/yolox-m-2026-12) |

Half-precision PyTorch weights (`*.pth`) sit next to each YOLOX result. They are the starting point for further fine-tuning.

YOLOX input: `images`, 1 x 3 x 1280 x 1280, BGR, 0 to 255, no normalisation; resize keeping the aspect ratio and pad the bottom and right with 114. The output holds raw box terms, then objectness and class scores after the sigmoid. The grid decode (strides 8, 16, 32) is not in the graph; `tools/eval_onnx.py` shows it.

## Layout

| Path | What it holds |
| --- | --- |
| `jobs/` | One shell script per step, run in name order: fetch and merge the data, train, export, score |
| `results/<job>/` | What that job wrote: `log.txt`, `status.json`, scores, models |
| `tools/` | Shared code: data conversion (`merge.py`, `yolo2coco.py`, `seaclear2yolo.py`), the YOLOX recipe (`yolox_common.sh`, `yolox_aerial_exp.py`), export (`yolox_export.py`, `onnx_simplify.py`) and scoring (`eval_onnx.py`) |
| `runner.py`, `setup.sh` | The job runner for a GPU machine that can reach GitHub but cannot be reached itself |

Jobs `050`, `052`, `063` and `075` are a separate piece of work that shared the machine: evaluations of small language models for OpenNVR's camera agent.

## Running it again

The recipe needs one NVIDIA GPU. The runs here used an L40S (46 GB) with 20 GB of disk, which is tight: the jobs delete archives as they go for that reason.

1. On the GPU machine, run `setup.sh`. It clones the repository, asks for a GitHub token that may push to it, and starts `runner.py` in tmux. The runs recorded here were made from the branch the work started on (`gpu-jobs`); set `RUNNER_BRANCH` to run from another branch.
2. Push a job script to `jobs/`. The runner runs each job that has no result yet, one at a time, and pushes `results/<job>/` back, with the log updated every two minutes while it runs.
3. Stop the runner with `touch STOP` in the clone, and delete the stored token afterwards.

The YOLOX jobs install Megvii's YOLOX at a pinned commit (`6ddff482`) and its COCO weights, and check that no Ultralytics code is in that environment. A YOLOX-s run of 60 epochs took about 3.5 hours for aerial and 2.3 hours for ROV; YOLOX-m took about 5.5 and 3.8 hours.

Two things the failed jobs taught, kept in the history for that reason:

- YOLOX keeps a full checkpoint for every evaluated epoch. On a small disk that fills it (job `077` stopped in epoch 56; `079` finished it).
- UAV-OBB cannot be downloaded by a script from Mendeley Data; it was fetched in a browser and copied over.

## On a Qualcomm NPU

The YOLOX models were quantised to 8 bits and compiled for the QCS8275 (Arduino Ventuno Q) on Qualcomm AI Hub, with the head split into separate box and score outputs ([`yolox_split_head.py`](https://github.com/open-nvr/open-nvr/blob/main/detect-pipeline/scripts/yolox_split_head.py) in the open-nvr repository) and 100 of the calibration images in `calibration-200.tar`.

| 8-bit model | Validation | Test | AI Hub hosted device |
| --- | --- | --- | --- |
| Aerial YOLOX-s | 0.823 / 0.536 | not scored | 9.7 ms |
| Aerial YOLOX-m | 0.836 / 0.553 | not scored | 18.4 ms |
| ROV YOLOX-s | 0.474 / 0.292 | 0.398 / 0.257 | 9.9 ms |
| ROV YOLOX-m | 0.494 / 0.333 | 0.426 / 0.296 | 18.6 ms |

- Quantise with `--range_scheme min_max`. With AI Hub's default, the score output was clipped to about 0.0007 and the model detected nothing: in these scenes nearly every score cell is empty, so the real detections were treated as outliers.
- Use the simplified exports (`*-sim.onnx`, job `083`) for the head split. An export that was not simplified keeps Shape nodes the split script cannot handle.
- The accuracy figures were measured on a CPU with the quantised ONNX files. Speed is from AI Hub's hosted device with nothing else running; neither has been measured on a board running OpenNVR yet.
- The compiled files are not published here.

## Data

| Dataset | Licence | Source |
| --- | --- | --- |
| SeaDronesSee object detection v2 | CC0 1.0 | Varga, Kiefer, Messmer, Zell, *SeaDronesSee: A Maritime Benchmark for Detecting Humans in Open Water*, WACV 2022 |
| UAV-OBB v4 | CC BY 4.0 | Mendeley Data, doi:10.17632/6snrjwcpkh.4 |
| SeaClear Marine Debris Dataset | CC BY 4.0 | TU Delft / SeaClear, doi:10.4121/4f1dff25-e157-4399-a5d4-478055461689 |

The training images are not in this repository; the jobs download them. The two `calibration-200.tar` files and the preview images in `results/` are frames of these datasets, under the licences above.

## Licences

- YOLOX models and weights trained here: AGPL-3.0-or-later, Copyright (c) 2026 OpenNVR, with a commercial licence available from contact@opennvr.org for a product that cannot ship AGPL. They are trained from Megvii's YOLOX code and COCO weights (Apache-2.0, Copyright (c) 2021-2022 Megvii Inc.), whose notice travels with them.
- YOLO26 models and weights: AGPL-3.0 (derivatives of Ultralytics YOLO26).
- Scripts in `jobs/`, `tools/`, `runner.py` and `setup.sh`: AGPL-3.0, like the main project (see `LICENSE`).

## Credit

The training, the tools, the runner and the Qualcomm quantisation are the work of the OpenNVR team.
