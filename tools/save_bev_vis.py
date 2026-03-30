import os
import argparse
import pickle
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from pcdet.config import cfg, cfg_from_yaml_file
from pcdet.datasets import build_dataloader


def box_corners_bev(box):
    """
    box: [x, y, z, dx, dy, dz, yaw]  (OpenPCDet常见格式)
    return (4,2) corners in BEV
    """
    x, y, z, dx, dy, dz, yaw = box[:7]
    # local corners (counter-clockwise)
    local = np.array([
        [ dx/2,  dy/2],
        [ dx/2, -dy/2],
        [-dx/2, -dy/2],
        [-dx/2,  dy/2],
    ], dtype=np.float32)
    c, s = np.cos(yaw), np.sin(yaw)
    R = np.array([[c, -s],
                  [s,  c]], dtype=np.float32)
    corners = local @ R.T
    corners[:, 0] += x
    corners[:, 1] += y
    return corners


def draw_bev(points_xy, boxes=None, scores=None, labels=None, score_thr=0.25,
             xlim=(-60, 60), ylim=(-60, 60), out_path="out.png", title=None):
    plt.figure(figsize=(8, 8), dpi=150)
    # 点云（俯视）
    plt.scatter(points_xy[:, 0], points_xy[:, 1], s=0.15, alpha=0.8)

    # 画框
    if boxes is not None and len(boxes) > 0:
        for i in range(len(boxes)):
            sc = float(scores[i]) if scores is not None else 1.0
            if sc < score_thr:
                continue
            b = boxes[i]
            corners = box_corners_bev(b)
            poly = np.vstack([corners, corners[0]])
            plt.plot(poly[:, 0], poly[:, 1], linewidth=1.2)

            # 画朝向（从中心指向前边中点）
            cx, cy = b[0], b[1]
            front_mid = (corners[0] + corners[1]) / 2.0
            plt.arrow(cx, cy, front_mid[0] - cx, front_mid[1] - cy,
                      length_includes_head=True, head_width=0.8, head_length=1.2)

    plt.xlim(*xlim)
    plt.ylim(*ylim)
    plt.gca().set_aspect('equal', adjustable='box')
    plt.xlabel("x (m)")
    plt.ylabel("y (m)")
    if title:
        plt.title(title)
    plt.tight_layout()
    os.makedirs(os.path.dirname(out_path), exist_ok=True)
    plt.savefig(out_path)
    plt.close()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--cfg_file", required=True)
    ap.add_argument("--result_pkl", required=True)
    ap.add_argument("--out_dir", required=True)
    ap.add_argument("--num", type=int, default=50)
    ap.add_argument("--score_thr", type=float, default=0.25)
    ap.add_argument("--xlim", type=float, nargs=2, default=[-60, 60])
    ap.add_argument("--ylim", type=float, nargs=2, default=[-60, 60])
    args = ap.parse_args()

    cfg_from_yaml_file(args.cfg_file, cfg)
    import logging
    logger = logging.getLogger('vis')
    logger.setLevel(logging.INFO)
    if not logger.handlers:
        h = logging.StreamHandler()
        h.setLevel(logging.INFO)
        logger.addHandler(h)

    # 构建 val dataloader（不打乱，方便对齐 result.pkl）
    dataset, dataloader, _ = build_dataloader(
        dataset_cfg=cfg.DATA_CONFIG,
        class_names=cfg.CLASS_NAMES,
        batch_size=1,
        dist=False,
        workers=0,
        logger=logger,
        training=False,
        merge_all_iters_to_one_epoch=False,
        total_epochs=1
    )

    preds = pickle.load(open(args.result_pkl, "rb"))
    # 常见：preds 是 list，长度与 val set 相同
    if not isinstance(preds, list):
        raise RuntimeError(f"Unsupported result.pkl type: {type(preds)} (expect list)")

    n = min(args.num, len(dataset), len(preds))
    print(f"[INFO] dataset_len={len(dataset)} preds_len={len(preds)} -> export {n} frames")

    for i in range(n):
        data = dataset[i]
        # OpenPCDet 常见 points: (N, >=3)
        pts = data["points"]
        pts_xy = pts[:, :2]

        pred_i = preds[i]
        # 常见 key：pred_boxes/pred_scores/pred_labels
        boxes = pred_i.get("pred_boxes", None)
        scores = pred_i.get("pred_scores", None)
        labels = pred_i.get("pred_labels", None)

        # 转 numpy
        if hasattr(boxes, "cpu"):
            boxes = boxes.cpu().numpy()
        if hasattr(scores, "cpu"):
            scores = scores.cpu().numpy()
        if hasattr(labels, "cpu"):
            labels = labels.cpu().numpy()

        # 一些分支会用 "boxes_lidar/scores/labels" 等命名，做个兜底
        if boxes is None and "boxes_lidar" in pred_i:
            boxes = pred_i["boxes_lidar"]
            if hasattr(boxes, "cpu"):
                boxes = boxes.cpu().numpy()
        if scores is None and "scores" in pred_i:
            scores = pred_i["scores"]
            if hasattr(scores, "cpu"):
                scores = scores.cpu().numpy()
        if labels is None and "labels" in pred_i:
            labels = pred_i["labels"]
            if hasattr(labels, "cpu"):
                labels = labels.cpu().numpy()

        frame_id = pred_i.get("frame_id", pred_i.get("metadata", {}).get("token", f"{i:06d}"))
        out_path = os.path.join(args.out_dir, f"{i:06d}_{frame_id}.png")

        title = f"idx={i} frame={frame_id}"
        draw_bev(
            pts_xy,
            boxes=boxes,
            scores=scores,
            labels=labels,
            score_thr=args.score_thr,
            xlim=tuple(args.xlim),
            ylim=tuple(args.ylim),
            out_path=out_path,
            title=title
        )

    print(f"[DONE] Saved PNGs to: {args.out_dir}")


if __name__ == "__main__":
    main()
