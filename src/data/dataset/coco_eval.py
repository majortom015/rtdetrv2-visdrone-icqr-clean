"""
# Copyright (c) Facebook, Inc. and its affiliates. All Rights Reserved
COCO evaluator that works in distributed mode.
Mostly copy-paste from https://github.com/pytorch/vision/blob/edfd5a7/references/detection/coco_eval.py
The difference is that there is less copy-pasting from pycocotools
in the end of the file, as python3 can suppress prints with contextlib

# MiXaiLL76 replacing pycocotools with faster-coco-eval for better performance and support.
"""

from ...core import register
from faster_coco_eval.utils.pytorch import FasterCocoEvaluator

@register()
class CocoEvaluator(FasterCocoEvaluator):
    def __init__(
        self,
        coco_gt,
        iou_types,
        lvis_style=False,
        ranges={
            "small": [0**2, 32**2],
            "medium": [32**2, 96**2],
            "large": [96**2, 1e5**2],
        },
    ):
        super().__init__(
            coco_gt=coco_gt,
            iou_types=iou_types,
            lvis_style=lvis_style,
            ranges=ranges,
        )
