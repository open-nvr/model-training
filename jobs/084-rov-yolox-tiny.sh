#!/usr/bin/env bash
# ROV model for a box without an NPU: YOLOX-tiny (Megvii, Apache-2.0) from
# its COCO weights at 1280 px, the recipe of 081 on the same Seaclear split
# (080), so its scores sit next to YOLOX-s, YOLOX-m and YOLO26n in 081/082.
# Tiny is about half the work of s per frame. The data is still on the box.
export YX_TASK=rov
source "$(dirname "$0")/../tools/yolox_common.sh"
train_and_report tiny "${YOLOX_TINY_BATCH:-16}"
simplify_run tiny
