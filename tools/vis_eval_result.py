import os
import argparse
import pickle
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Polygon


def load_pickle(path):
    with open(path, "rb") as f:
        return pickle.load(f)


def build_token_to_info(info_pkl):
    infos = load_pickle(info_pkl)
    if isinstance(infos, dict) and "infos" in infos:
        infos = infos["infos"]

    token_to_info = {}
    for info in infos:
        token = info.get("token", None)
        if token is not None:
            token_to_info[token] = info
    return token_to_info


def remap_lidar_path(lidar_path: str, lidar_root: str):
    if lidar_path is None:
        return None

    lidar_path = str(lidar_path)

    if os.path.exists(lidar_path):
        return lidar_path

    old_root = "/root/data/nuscenes"
    if lidar_path.startswith(old_root):
        new_path = lidar_root + lidar_path[len(old_root):]
        if os.path.exists(new_path):
            return new_path

    if not os.path.isabs(lidar_path):
        new_path = os.path.join(lidar_root, lidar_path)
        if os.path.exists(new_path):
            return new_path

    return None


def corners_bev_from_box(box7):
    x, y, z, dx, dy, dz, yaw = box7[:7]
    c, s = np.cos(yaw), np.sin(yaw)

    hx = dx / 2.0
    hy = dy / 2.0

    corners = np.array([
        [ hx,  hy],
        [ hx, -hy],
        [-hx, -hy],
        [-hx,  hy],
    ], dtype=np.float32)

    rot = np.array([[c, -s], [s, c]], dtype=np.float32)
    bev = corners @ rot.T
    bev[:, 0] += x
    bev[:, 1] += y
    return bev


def draw_box_bev(ax, box7, label=None, score=None, is_gt=False):
    bev = corners_bev_from_box(box7)

    if not is_gt:
        poly = Polygon(
            bev,
            closed=True,
            facecolor="red",
            edgecolor="red",
            alpha=1.0,
            linewidth=1.2
        )
        ax.add_patch(poly)
    # else:
    #     ax.add_patch(
    #         Polygon(
    #             bev,
    #             closed=True,
    #             fill=False,
    #             edgecolor="yellow",
    #             linewidth=1.0
    #         )
    #     )

    xs = np.r_[bev[:, 0], bev[0, 0]]
    ys = np.r_[bev[:, 1], bev[0, 1]]

    line_width = 1.2 if is_gt else 1.0
    line_color = "red" if is_gt else "yellow"
    ax.plot(xs, ys, linewidth=line_width, color=line_color)

    x, y, _, dx, dy, _, yaw = box7[:7]
    c, s = np.cos(yaw), np.sin(yaw)
    front_mid = np.array([x, y]) + np.array([c, s]) * (dx * 0.5)
    ax.plot([x, front_mid[0]], [y, front_mid[1]], linewidth=line_width, color=line_color)

    if label is not None or score is not None:
        txt = ""
        if label is not None:
            txt += str(label)
        if score is not None:
            txt += f":{score:.2f}" if txt else f"{score:.2f}"
        ax.text(bev[0, 0], bev[0, 1], txt, fontsize=6, color=line_color)


def bev_iou_aabb(box_a, box_b):
    xa, ya = box_a[0], box_a[1]
    dxa, dya = box_a[3], box_a[4]
    xb, yb = box_b[0], box_b[1]
    dxb, dyb = box_b[3], box_b[4]

    ax1, ay1 = xa - dxa / 2.0, ya - dya / 2.0
    ax2, ay2 = xa + dxa / 2.0, ya + dya / 2.0
    bx1, by1 = xb - dxb / 2.0, yb - dyb / 2.0
    bx2, by2 = xb + dxb / 2.0, yb + dyb / 2.0

    inter_x1 = max(ax1, bx1)
    inter_y1 = max(ay1, by1)
    inter_x2 = min(ax2, bx2)
    inter_y2 = min(ay2, by2)

    iw = max(0.0, inter_x2 - inter_x1)
    ih = max(0.0, inter_y2 - inter_y1)
    inter = iw * ih

    area_a = max(0.0, ax2 - ax1) * max(0.0, ay2 - ay1)
    area_b = max(0.0, bx2 - bx1) * max(0.0, by2 - by1)
    union = area_a + area_b - inter

    if union <= 0:
        return 0.0
    return inter / union


def classwise_nms(boxes, scores, labels, iou_thr=0.2, topk=30):
    boxes = np.asarray(boxes)
    scores = np.asarray(scores)
    labels = np.asarray(labels)

    keep_all = []

    for cls in np.unique(labels):
        idxs = np.where(labels == cls)[0]
        cls_boxes = boxes[idxs]
        cls_scores = scores[idxs]

        order = np.argsort(-cls_scores)
        selected_local = []

        while len(order) > 0:
            i = order[0]
            selected_local.append(i)

            remain = []
            for j in order[1:]:
                if bev_iou_aabb(cls_boxes[i], cls_boxes[j]) < iou_thr:
                    remain.append(j)
            order = np.array(remain, dtype=np.int64)

        keep_all.extend(idxs[selected_local].tolist())

    if len(keep_all) == 0:
        return np.array([], dtype=np.int64)

    keep_all = np.array(keep_all, dtype=np.int64)
    order = np.argsort(-scores[keep_all])
    keep_all = keep_all[order]

    if topk > 0:
        keep_all = keep_all[:topk]
    return keep_all


def filter_predictions(pred_boxes, pred_scores, pred_labels, score_thr=0.5, nms_iou_thr=0.2, topk=30):
    if pred_boxes is None or len(pred_boxes) == 0:
        return np.array([]), np.array([]), np.array([])

    pred_boxes = np.asarray(pred_boxes)
    pred_scores = np.asarray(pred_scores) if pred_scores is not None else np.ones(len(pred_boxes), dtype=np.float32)
    pred_labels = np.asarray(pred_labels) if pred_labels is not None else np.array(["obj"] * len(pred_boxes))

    keep = pred_scores >= score_thr
    pred_boxes = pred_boxes[keep]
    pred_scores = pred_scores[keep]
    pred_labels = pred_labels[keep]

    if len(pred_boxes) == 0:
        return np.array([]), np.array([]), np.array([])

    keep_idx = classwise_nms(
        pred_boxes,
        pred_scores,
        pred_labels,
        iou_thr=nms_iou_thr,
        topk=topk
    )

    pred_boxes = pred_boxes[keep_idx]
    pred_scores = pred_scores[keep_idx]
    pred_labels = pred_labels[keep_idx]

    return pred_boxes, pred_scores, pred_labels


def visualize_one(points,
                  pred_boxes=None,
                  pred_scores=None,
                  pred_labels=None,
                  gt_boxes=None,
                  gt_labels=None,
                  out_path="out.png",
                  score_thr=0.5,
                  nms_iou_thr=0.2,
                  topk=30,
                  point_size=0.15,
                  xlim=(-54, 54),
                  ylim=(-54, 54)):
    fig = plt.figure(figsize=(8, 8), dpi=180)
    ax = fig.add_subplot(111)

    ax.scatter(points[:, 0], points[:, 1], s=point_size)

    if gt_boxes is not None and len(gt_boxes) > 0:
        gt_boxes = np.asarray(gt_boxes)
        gt_labels = np.asarray(gt_labels) if gt_labels is not None else np.array(["gt"] * len(gt_boxes))
        for i, box in enumerate(gt_boxes):
            draw_box_bev(ax, box, label=gt_labels[i], score=None, is_gt=True)

    pred_boxes, pred_scores, pred_labels = filter_predictions(
        pred_boxes=pred_boxes,
        pred_scores=pred_scores,
        pred_labels=pred_labels,
        score_thr=score_thr,
        nms_iou_thr=nms_iou_thr,
        topk=topk
    )

    for i, box in enumerate(pred_boxes):
        draw_box_bev(ax, box, label=pred_labels[i], score=pred_scores[i], is_gt=False)

    ax.set_aspect("equal")
    ax.set_xlim(*xlim)
    ax.set_ylim(*ylim)
    ax.set_xlabel("x (m)")
    ax.set_ylabel("y (m)")
    ax.set_title(f"BEV visualization | score>={score_thr}, topk={topk}, nms={nms_iou_thr}")

    os.makedirs(os.path.dirname(out_path), exist_ok=True)
    plt.savefig(out_path, bbox_inches="tight")
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--result_pkl", required=True)
    parser.add_argument("--info_pkl", required=True)
    parser.add_argument("--lidar_root", required=True)
    parser.add_argument("--out_dir", required=True)
    parser.add_argument("--num_features", type=int, default=5)
    parser.add_argument("--score_thr", type=float, default=0.5)
    parser.add_argument("--nms_iou_thr", type=float, default=0.2)
    parser.add_argument("--topk", type=int, default=30)
    parser.add_argument("--max_frames", type=int, default=50)
    parser.add_argument("--with_gt", action="store_true")
    args = parser.parse_args()

    results = load_pickle(args.result_pkl)
    token_to_info = build_token_to_info(args.info_pkl)

    rendered = 0
    skipped = 0

    for idx, item in enumerate(results):
        metadata = item.get("metadata", {})
        token = metadata.get("token", None)

        if token is None:
            skipped += 1
            continue
        if token not in token_to_info:
            skipped += 1
            continue

        info = token_to_info[token]
        lidar_path = remap_lidar_path(info.get("lidar_path", None), args.lidar_root)

        if lidar_path is None or not os.path.exists(lidar_path):
            skipped += 1
            continue

        points = np.fromfile(lidar_path, dtype=np.float32).reshape(-1, args.num_features)

        pred_boxes = item.get("boxes_lidar", None)
        pred_scores = item.get("score", None)
        pred_labels = item.get("name", None)

        gt_boxes = info.get("gt_boxes", None) if args.with_gt else None
        gt_labels = info.get("gt_names", None) if args.with_gt else None

        out_path = os.path.join(args.out_dir, f"{idx:06d}_{token[:8]}_bev.png")

        visualize_one(
            points=points,
            pred_boxes=pred_boxes,
            pred_scores=pred_scores,
            pred_labels=pred_labels,
            gt_boxes=gt_boxes,
            gt_labels=gt_labels,
            out_path=out_path,
            score_thr=args.score_thr,
            nms_iou_thr=args.nms_iou_thr,
            topk=args.topk,
        )

        rendered += 1
        if rendered % 20 == 0:
            print(f"rendered={rendered}, skipped={skipped}", flush=True)

        if args.max_frames > 0 and rendered >= args.max_frames:
            break

    print(f"done. rendered={rendered}, skipped={skipped}, out_dir={args.out_dir}", flush=True)


if __name__ == "__main__":
    main()
