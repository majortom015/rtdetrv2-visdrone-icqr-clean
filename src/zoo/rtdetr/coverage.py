"""Training-only density-aware candidate coverage losses."""

import torch
import torch.nn.functional as F

from .box_ops import box_cxcywh_to_xyxy, box_iou, generalized_box_iou


def compute_small_weights(boxes, small_thr=0.0025, gamma=0.5, max_weight=3.0, eps=1e-6):
    """Return larger weights for normalized small boxes."""
    if boxes.numel() == 0:
        return boxes.new_zeros((0,))
    area = (boxes[:, 2] * boxes[:, 3]).clamp(min=eps)
    return (small_thr / area).clamp(min=1.0).pow(gamma).clamp(max=max_weight)


def compute_gt_crowdness(boxes, small_thr=0.0025, sigma_ratio=2.0, sigma_min=0.02):
    """Estimate box-derived local crowdness without explicit density labels."""
    if boxes.numel() == 0:
        return boxes.new_zeros((0,))

    centers = boxes[:, :2]
    wh = boxes[:, 2:].clamp(min=1e-6)
    area = wh[:, 0] * wh[:, 1]
    sigma = (area.sqrt() * sigma_ratio + sigma_min).clamp(min=sigma_min)

    dist2 = torch.cdist(centers, centers, p=2).pow(2)
    kernel = torch.exp(-dist2 / (2.0 * sigma[:, None].pow(2)))
    kernel.fill_diagonal_(0)
    small_mask = (area < small_thr).to(boxes.dtype)
    return (kernel * small_mask[None, :]).sum(dim=1)


def _pairwise_giou_loss(pred_boxes, target_boxes):
    pred_xyxy = box_cxcywh_to_xyxy(pred_boxes).clamp(0, 1)
    tgt_xyxy = box_cxcywh_to_xyxy(target_boxes).clamp(0, 1)
    return 1.0 - generalized_box_iou(pred_xyxy, tgt_xyxy).clamp(min=-1.0, max=1.0)


def _pairwise_iou(pred_boxes, target_boxes):
    pred_xyxy = box_cxcywh_to_xyxy(pred_boxes).clamp(0, 1)
    tgt_xyxy = box_cxcywh_to_xyxy(target_boxes).clamp(0, 1)
    iou, _ = box_iou(pred_xyxy, tgt_xyxy)
    return iou.clamp(min=0.0, max=1.0)


def density_aware_o2m_assign(
    pred_logits,
    pred_boxes,
    targets,
    num_classes,
    small_thr=0.0025,
    crowd_alpha=0.5,
    small_gamma=0.5,
    max_small_weight=3.0,
    base_k=1,
    min_k=1,
    max_k=5,
    max_pos=512,
    cost_class=1.0,
    cost_center=2.0,
    cost_scale=1.0,
    cost_giou=2.0,
    redundancy_eta=0.0,
):
    """Select density-adaptive O2M positives from dense encoder candidates.

    Returns list[(src_idx, tgt_idx)] plus per-image GT weights. The assignment is
    greedy and training-only; it never changes inference-time query selection.
    """
    assignments = []
    gt_weights = []
    diagnostics = []
    bs, num_candidates = pred_boxes.shape[:2]
    prob = pred_logits.sigmoid()

    for b in range(bs):
        tgt_boxes = targets[b]["boxes"]
        tgt_labels = targets[b]["labels"]
        num_gt = len(tgt_labels)
        device = pred_boxes.device

        if num_gt == 0:
            assignments.append((
                torch.zeros(0, dtype=torch.int64, device=device),
                torch.zeros(0, dtype=torch.int64, device=device),
            ))
            gt_weights.append(torch.zeros(0, dtype=pred_boxes.dtype, device=device))
            diagnostics.append({
                "num_pos": pred_boxes.new_tensor(0.0),
                "mean_crowd": pred_boxes.new_tensor(0.0),
                "mean_small_weight": pred_boxes.new_tensor(0.0),
            })
            continue

        small_weight = compute_small_weights(
            tgt_boxes,
            small_thr=small_thr,
            gamma=small_gamma,
            max_weight=max_small_weight,
        )
        crowdness = compute_gt_crowdness(tgt_boxes, small_thr=small_thr)
        priority = small_weight * (1.0 + crowd_alpha * crowdness)
        k_per_gt = (base_k * priority).round().clamp(min=min_k, max=max_k).to(torch.int64)

        p_boxes = pred_boxes[b]
        p_prob = prob[b]
        center_dist = torch.cdist(p_boxes[:, :2], tgt_boxes[:, :2], p=1)
        norm = tgt_boxes[:, 2:].prod(dim=-1).sqrt().clamp(min=1e-3)
        center_cost = center_dist / norm[None, :]

        pred_wh = p_boxes[:, 2:].clamp(min=1e-5)
        tgt_wh = tgt_boxes[:, 2:].clamp(min=1e-5)
        scale_cost = (pred_wh[:, None, :].log() - tgt_wh[None, :, :].log()).abs().sum(dim=-1)

        cls_cost = -p_prob[:, tgt_labels]
        giou_cost = _pairwise_giou_loss(p_boxes, tgt_boxes)
        total_cost = (
            cost_class * cls_cost
            + cost_center * center_cost
            + cost_scale * scale_cost
            + cost_giou * giou_cost
        )

        order = torch.argsort(priority, descending=True)
        selected_src = []
        selected_tgt = []
        per_gt_selected = {}
        used_pairs = set()
        used_candidates = set()

        for tgt_idx in order.tolist():
            k = int(k_per_gt[tgt_idx].item())
            if len(selected_src) >= max_pos:
                break
            score = total_cost[:, tgt_idx].clone()

            if redundancy_eta > 0 and tgt_idx in per_gt_selected and len(per_gt_selected[tgt_idx]) > 0:
                prev = torch.tensor(per_gt_selected[tgt_idx], dtype=torch.int64, device=device)
                prev_centers = p_boxes[prev, :2]
                dist2 = torch.cdist(p_boxes[:, :2], prev_centers, p=2).pow(2)
                rho = norm[tgt_idx].clamp(min=0.02)
                redundancy = torch.exp(-dist2 / (2.0 * rho.pow(2))).max(dim=1).values
                score = score + redundancy_eta * redundancy

            for cand_idx in torch.argsort(score).tolist():
                pair = (cand_idx, tgt_idx)
                if pair in used_pairs or cand_idx in used_candidates:
                    continue
                selected_src.append(cand_idx)
                selected_tgt.append(tgt_idx)
                used_pairs.add(pair)
                used_candidates.add(cand_idx)
                per_gt_selected.setdefault(tgt_idx, []).append(cand_idx)
                if len(per_gt_selected[tgt_idx]) >= k or len(selected_src) >= max_pos:
                    break

        if selected_src:
            src_idx = torch.tensor(selected_src, dtype=torch.int64, device=device)
            tgt_idx = torch.tensor(selected_tgt, dtype=torch.int64, device=device)
        else:
            src_idx = torch.zeros(0, dtype=torch.int64, device=device)
            tgt_idx = torch.zeros(0, dtype=torch.int64, device=device)

        assignments.append((src_idx, tgt_idx))
        gt_weights.append(priority.detach())
        diagnostics.append({
            "num_pos": pred_boxes.new_tensor(float(len(selected_src))),
            "mean_crowd": crowdness.mean().detach(),
            "mean_small_weight": small_weight.mean().detach(),
        })

    return assignments, gt_weights, diagnostics


def coverage_losses(
    outputs,
    targets,
    num_classes,
    alpha=0.75,
    gamma=2.0,
    small_thr=0.0025,
    crowd_alpha=0.5,
    small_gamma=0.5,
    max_small_weight=3.0,
    base_k=1,
    min_k=1,
    max_k=5,
    max_pos=512,
    cost_class=1.0,
    cost_center=2.0,
    cost_scale=1.0,
    cost_giou=2.0,
    redundancy_eta=0.0,
    cls_weight=1.0,
    bbox_weight=2.0,
    giou_weight=1.0,
    center_weight=0.5,
    hard_neg_ratio=3,
):
    dense = outputs["enc_dense_outputs"]
    pred_logits = dense["pred_logits"]
    pred_boxes = dense["pred_boxes"]

    indices, gt_weights, diagnostics = density_aware_o2m_assign(
        pred_logits,
        pred_boxes,
        targets,
        num_classes,
        small_thr=small_thr,
        crowd_alpha=crowd_alpha,
        small_gamma=small_gamma,
        max_small_weight=max_small_weight,
        base_k=base_k,
        min_k=min_k,
        max_k=max_k,
        max_pos=max_pos,
        cost_class=cost_class,
        cost_center=cost_center,
        cost_scale=cost_scale,
        cost_giou=cost_giou,
        redundancy_eta=redundancy_eta,
    )

    total_pos = sum(len(src) for src, _ in indices)
    normalizer = max(total_pos, 1)
    target_scores = torch.zeros_like(pred_logits)
    target_classes = torch.zeros_like(pred_logits)
    valid_cls_mask = torch.zeros_like(pred_logits, dtype=torch.bool)

    batch_src = []
    tgt_boxes_all = []
    src_boxes_all = []
    pair_weights = []

    for b, (src_idx, tgt_idx) in enumerate(indices):
        if len(src_idx) == 0:
            continue
        labels = targets[b]["labels"][tgt_idx]
        boxes = targets[b]["boxes"][tgt_idx]
        src_boxes = pred_boxes[b, src_idx]

        iou = _pairwise_iou(src_boxes, boxes).diag().detach()
        target_classes[b, src_idx, labels] = 1.0
        target_scores[b, src_idx, labels] = iou.clamp(min=0.05)
        valid_cls_mask[b, src_idx, labels] = True

        num_neg = min(pred_logits.shape[1], max(1, len(src_idx) * hard_neg_ratio))
        neg_scores = pred_logits[b].sigmoid().max(dim=-1).values
        neg_scores[src_idx] = -1
        hard_neg = torch.topk(neg_scores, k=num_neg).indices
        valid_cls_mask[b, hard_neg, :] = True

        batch_src.append((b, src_idx))
        tgt_boxes_all.append(boxes)
        src_boxes_all.append(src_boxes)
        pair_weights.append(gt_weights[b][tgt_idx])

    pred_score = pred_logits.sigmoid().detach()
    raw_cls_loss = F.binary_cross_entropy_with_logits(
        pred_logits,
        target_scores,
        weight=alpha * pred_score.pow(gamma) * (1.0 - target_classes) + target_scores,
        reduction="none",
    )
    cls_loss = raw_cls_loss[valid_cls_mask].sum() / max(int(valid_cls_mask.sum().item()), 1)

    loss_bbox = pred_logits.new_tensor(0.0)
    loss_giou = pred_logits.new_tensor(0.0)
    loss_center = pred_logits.new_tensor(0.0)

    if src_boxes_all:
        src_boxes = torch.cat(src_boxes_all, dim=0)
        tgt_boxes = torch.cat(tgt_boxes_all, dim=0)
        weights = torch.cat(pair_weights, dim=0).to(src_boxes.dtype).detach()
        weights = weights / weights.mean().clamp(min=1e-6)

        l1 = F.l1_loss(src_boxes, tgt_boxes, reduction="none").sum(dim=-1)
        giou = 1.0 - torch.diag(generalized_box_iou(
            box_cxcywh_to_xyxy(src_boxes).clamp(0, 1),
            box_cxcywh_to_xyxy(tgt_boxes).clamp(0, 1),
        ))
        center = (src_boxes[:, :2] - tgt_boxes[:, :2]).abs().sum(dim=-1) / tgt_boxes[:, 2:].prod(dim=-1).sqrt().clamp(min=1e-3)

        loss_bbox = (l1 * weights).sum() / normalizer
        loss_giou = (giou * weights).sum() / normalizer
        loss_center = (center * weights).sum() / normalizer

    diag_num_pos = torch.stack([d["num_pos"] for d in diagnostics]).mean()
    diag_crowd = torch.stack([d["mean_crowd"] for d in diagnostics]).mean()
    diag_small = torch.stack([d["mean_small_weight"] for d in diagnostics]).mean()

    return {
        "loss_dcc_cls": cls_loss * cls_weight,
        "loss_dcc_bbox": loss_bbox * bbox_weight,
        "loss_dcc_giou": loss_giou * giou_weight,
        "loss_dcc_center": loss_center * center_weight,
        "dcc_num_pos": diag_num_pos.detach(),
        "dcc_crowd": diag_crowd.detach(),
        "dcc_small_weight": diag_small.detach(),
    }, indices, gt_weights


def uncertainty_loss(outputs, targets, indices, num_classes, weight_small=0.5, weight_crowd=0.3, small_thr=0.0025):
    if "pred_uncertainty" not in outputs:
        return outputs["pred_boxes"].new_tensor(0.0)

    pred_unc = outputs["pred_uncertainty"]
    pred_boxes = outputs["pred_boxes"]
    batch_idx = torch.cat([torch.full_like(src, i) for i, (src, _) in enumerate(indices)])
    src_idx = torch.cat([src for src, _ in indices])
    if len(src_idx) == 0:
        return pred_boxes.new_tensor(0.0)

    src_boxes = pred_boxes[batch_idx, src_idx]
    src_unc = pred_unc[batch_idx, src_idx].clamp(min=-4.0, max=4.0)
    tgt_boxes = torch.cat([t["boxes"][j] for t, (_, j) in zip(targets, indices)], dim=0)

    weights = []
    for t, (_, j) in zip(targets, indices):
        if len(j) == 0:
            continue
        boxes = t["boxes"]
        small = compute_small_weights(boxes, small_thr=small_thr)
        crowd = compute_gt_crowdness(boxes, small_thr=small_thr)
        weights.append(1.0 + weight_small * (small[j] - 1.0) + weight_crowd * crowd[j])
    weights = torch.cat(weights, dim=0).to(src_boxes.dtype).detach()
    weights = weights / weights.mean().clamp(min=1e-6)

    l1 = (src_boxes - tgt_boxes).abs()
    loss = torch.exp(-src_unc) * l1 + src_unc
    return (loss.sum(dim=-1) * weights).sum() / max(len(src_idx), 1)
