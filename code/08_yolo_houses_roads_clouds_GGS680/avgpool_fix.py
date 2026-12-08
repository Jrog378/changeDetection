"""Use mean pooling instead of max pooling in YOLO's SPPF block (the only pooling layer in YOLO26-seg).

    import avgpool_fix   # before building / training the model, like mps_fix

Each 5x5 max pool becomes a 5x5 average pool (stride 1, same size out). count_include_pad=False: at the borders
only the in-image cells are averaged, so the zero padding does not pull the mean down (as mean_pooling_layer in the
notebook). The pool has no weights, so the COCO-pretrained weights still load; the layers after it were trained on
max-pooled features and adapt during training. The swap is saved inside the checkpoint, so a model trained with this
patch keeps mean pooling when loaded later, even without this import.
"""
import torch.nn as nn
from ultralytics.nn.modules import block

_orig_init = block.SPPF.__init__


def _init(self, c1, c2, k=5, n=3, shortcut=False):
    _orig_init(self, c1, c2, k, n, shortcut)
    self.m = nn.AvgPool2d(kernel_size=k, stride=1, padding=k // 2, count_include_pad=False)


block.SPPF.__init__ = _init
