"""Work-around for an Apple-GPU (MPS) bug in Ultralytics training. Import before model.train(...):

    import mps_fix  # noqa: F401

On MPS, boolean-mask indexing of large expanded tensors can return the wrong number of elements. In Ultralytics'
TaskAlignedAssigner.get_box_metrics the same mask picks predicted and ground-truth boxes, so both picks must be equal in
size; on MPS they sometimes are not, and training stops with
    RuntimeError: The size of tensor a (41042) must match the size of tensor b (63032) at non-singleton dimension 0
(seen on HRC_WHU at epoch 17, torch 2.10.0, ultralytics 8.4.86). This patch runs only that step on the CPU and moves the
result back; the maths is unchanged. The tensors are small (batch x boxes x anchors), so the cost is a few ms per batch.
"""
from ultralytics.utils import tal

_original = tal.TaskAlignedAssigner.get_box_metrics


def _get_box_metrics(self, pd_scores, pd_bboxes, gt_labels, gt_bboxes, mask_gt):
    if pd_bboxes.device.type != "mps":
        return _original(self, pd_scores, pd_bboxes, gt_labels, gt_bboxes, mask_gt)
    dev = pd_bboxes.device
    align_metric, overlaps = _original(self, pd_scores.cpu(), pd_bboxes.cpu(), gt_labels.cpu(), gt_bboxes.cpu(),
                                       mask_gt.cpu())
    return align_metric.to(dev), overlaps.to(dev)


if getattr(tal.TaskAlignedAssigner.get_box_metrics, "__name__", "") != "_get_box_metrics":
    tal.TaskAlignedAssigner.get_box_metrics = _get_box_metrics
