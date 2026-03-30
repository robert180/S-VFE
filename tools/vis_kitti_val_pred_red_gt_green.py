import argparse
from pathlib import Path

import cv2
import numpy as np
import torch

from pcdet.config import cfg, cfg_from_yaml_file
from pcdet.datasets import build_dataloader
from pcdet.models import build_network, load_data_to_gpu
from pcdet.utils import common_utils


GT_COLOR = (0, 255, 0)      # 绿色 GT
PRED_COLOR = (0, 0, 255)    # 红色 Prediction
POINT_COLOR = (90, 90, 90)  # 深灰点云
TEXT_COLOR = (0, 0, 0)      # 黑色文字


def parse_config():
    parser = argparse.ArgumentParser(
        description='Visualize KITTI val predictions and GT in BEV (one-click version)'
    )
    parser.add_argument('--cfg_file', type=str, required=True)
    parser.add_argument('--ckpt', type=str, required=True)
    parser.add_argument('--save_dir', type=str, required=True)
    parser.add_argument('--batch_size', type=int, default=1)
    parser.add_argument('--workers', type=int, default=2)
    parser.add_argument('--score_thresh', type=float, default=0.2)
    parser.add_argument('--max_samples', type=int, default=50)
    parser.add_argument('--show_pred_class', action='store_true', help='show predicted class name, but not score')
    parser.add_argument('--line_thickness', type=int, default=2, help='bbox and heading line thickness')
    args = parser.parse_args()

    cfg_from_yaml_file(args.cfg_file, cfg)

    # 强制切到 val，确保可以读取 GT
    cfg.DATA_CONFIG.DATA_SPLIT['test'] = 'val'
    cfg.DATA_CONFIG.INFO_PATH['test'] = ['kitti_infos_val.pkl']

    return args, cfg


def rotate_points(points, angle):
    c = np.cos(angle)
    s = np.sin(angle)
    rot_mat = np.array([[c, -s], [s, c]], dtype=np.float32)
    return points @ rot_mat.T


def boxes_to_corners_bev(boxes3d):
    corners_list = []
    for box in boxes3d:
        x, y, _, dx, dy, _, heading = box[:7]
        local_corners = np.array([
            [dx / 2, dy / 2],
            [dx / 2, -dy / 2],
            [-dx / 2, -dy / 2],
            [-dx / 2, dy / 2],
        ], dtype=np.float32)
        rotated = rotate_points(local_corners, heading)
        rotated[:, 0] += x
        rotated[:, 1] += y
        corners_list.append(rotated)

    if len(corners_list) == 0:
        return np.zeros((0, 4, 2), dtype=np.float32)
    return np.stack(corners_list, axis=0)


def world_to_image(points_xy, point_cloud_range, image_size):
    x_min, y_min, _, x_max, y_max, _ = point_cloud_range
    h, w = image_size

    x = points_xy[:, 0]
    y = points_xy[:, 1]

    # x forward -> image bottom to top, y mirrored for common KITTI BEV view
    u = (y_max - y) / (y_max - y_min) * (w - 1)
    v = (x_max - x) / (x_max - x_min) * (h - 1)

    return np.stack([u, v], axis=1).astype(np.int32)


def draw_bev_points(image, points, point_cloud_range):
    if points.shape[0] == 0:
        return image

    pts_xy = points[:, :2]
    img_pts = world_to_image(pts_xy, point_cloud_range, image.shape[:2])

    for pt in img_pts:
        u, v = pt
        if 1 <= u < image.shape[1] - 1 and 1 <= v < image.shape[0] - 1:
            cv2.circle(image, (u, v), 1, POINT_COLOR, -1, lineType=cv2.LINE_AA)
    return image


def draw_box_bev(image, box, color, point_cloud_range, thickness=2):
    corners = boxes_to_corners_bev(box[None, :])[0]
    corners_img = world_to_image(corners, point_cloud_range, image.shape[:2])

    # box outline
    for i in range(4):
        p1 = tuple(corners_img[i])
        p2 = tuple(corners_img[(i + 1) % 4])
        cv2.line(image, p1, p2, color, thickness, lineType=cv2.LINE_AA)

    # heading line
    center = np.array([[box[0], box[1]]], dtype=np.float32)
    head_local = np.array([[box[3] / 2, 0]], dtype=np.float32)
    head_global = rotate_points(head_local, box[6])
    head_global[:, 0] += box[0]
    head_global[:, 1] += box[1]

    center_img = world_to_image(center, point_cloud_range, image.shape[:2])[0]
    head_img = world_to_image(head_global, point_cloud_range, image.shape[:2])[0]
    cv2.line(image, tuple(center_img), tuple(head_img), color, thickness, lineType=cv2.LINE_AA)

    return image


def draw_box_label(image, box, text, point_cloud_range):
    center_xy = np.array([[box[0], box[1]]], dtype=np.float32)
    center_img = world_to_image(center_xy, point_cloud_range, image.shape[:2])[0]

    text_x = int(center_img[0]) + 3
    text_y = int(center_img[1]) - 3

    (tw, th), baseline = cv2.getTextSize(text, cv2.FONT_HERSHEY_SIMPLEX, 0.45, 1)
    cv2.rectangle(
        image,
        (text_x - 1, text_y - th - 3),
        (text_x + tw + 2, text_y + baseline + 2),
        (255, 255, 255),
        -1
    )
    cv2.putText(
        image,
        text,
        (text_x, text_y),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.45,
        TEXT_COLOR,
        1,
        lineType=cv2.LINE_AA
    )
    return image


def build_val_dataloader(cfg_local, args, logger):
    dataset, dataloader, _ = build_dataloader(
        dataset_cfg=cfg_local.DATA_CONFIG,
        class_names=cfg_local.CLASS_NAMES,
        batch_size=args.batch_size,
        dist=False,
        workers=args.workers,
        logger=logger,
        training=False
    )
    return dataset, dataloader


def main():
    args, cfg_local = parse_config()
    logger = common_utils.create_logger()

    save_dir = Path(args.save_dir)
    save_dir.mkdir(parents=True, exist_ok=True)

    dataset, dataloader = build_val_dataloader(cfg_local, args, logger)

    model = build_network(
        model_cfg=cfg_local.MODEL,
        num_class=len(cfg_local.CLASS_NAMES),
        dataset=dataset
    )

    ckpt_path = Path(args.ckpt)
    if not ckpt_path.exists():
        raise FileNotFoundError(f'Checkpoint not found: {ckpt_path}')

    model.load_params_from_file(filename=str(ckpt_path), logger=logger, to_cpu=False)
    model.cuda()
    model.eval()

    point_cloud_range = cfg_local.DATA_CONFIG.POINT_CLOUD_RANGE
    image_size = (1000, 1000)

    sample_count = 0
    with torch.no_grad():
        for batch_dict in dataloader:
            load_data_to_gpu(batch_dict)
            pred_dicts, _ = model(batch_dict)

            for b in range(len(pred_dicts)):
                if sample_count >= args.max_samples:
                    logger.info('Reached max_samples. Done.')
                    return

                frame_id = batch_dict['frame_id'][b]
                points = batch_dict['points'].cpu().numpy()
                cur_points = points[points[:, 0] == b][:, 1:]

                image = np.ones((image_size[0], image_size[1], 3), dtype=np.uint8) * 255
                image = draw_bev_points(image, cur_points, point_cloud_range)

                # Draw GT first: green outline + heading + class label
                if 'gt_boxes' in batch_dict:
                    gt_boxes = batch_dict['gt_boxes'][b].cpu().numpy()
                    valid_mask = np.abs(gt_boxes).sum(axis=1) > 0
                    gt_boxes = gt_boxes[valid_mask]

                    for gt_box in gt_boxes:
                        image = draw_box_bev(
                            image=image,
                            box=gt_box[:7],
                            color=GT_COLOR,
                            point_cloud_range=point_cloud_range,
                            thickness=args.line_thickness
                        )

                        gt_label = int(gt_box[-1])
                        if 1 <= gt_label <= len(cfg_local.CLASS_NAMES):
                            gt_class_name = cfg_local.CLASS_NAMES[gt_label - 1]
                            image = draw_box_label(
                                image=image,
                                box=gt_box[:7],
                                text=gt_class_name,
                                point_cloud_range=point_cloud_range
                            )

                # Draw predictions: red outline + heading, no score
                pred_boxes = pred_dicts[b]['pred_boxes'].cpu().numpy()
                pred_scores = pred_dicts[b]['pred_scores'].cpu().numpy()
                pred_labels = pred_dicts[b]['pred_labels'].cpu().numpy()

                keep = pred_scores >= args.score_thresh
                pred_boxes = pred_boxes[keep]
                pred_scores = pred_scores[keep]
                pred_labels = pred_labels[keep]

                for box, label in zip(pred_boxes, pred_labels):
                    image = draw_box_bev(
                        image=image,
                        box=box[:7],
                        color=PRED_COLOR,
                        point_cloud_range=point_cloud_range,
                        thickness=args.line_thickness
                    )

                    if args.show_pred_class:
                        class_name = cfg_local.CLASS_NAMES[label - 1]
                        image = draw_box_label(
                            image=image,
                            box=box[:7],
                            text=class_name,
                            point_cloud_range=point_cloud_range
                        )

                cv2.putText(
                    image, 'Prediction: red outline', (20, 30),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.7, PRED_COLOR, 2
                )
                cv2.putText(
                    image, 'GT: green outline + class', (20, 60),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.7, GT_COLOR, 2
                )
                cv2.putText(
                    image, f'frame_id: {frame_id}', (20, 100),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 0, 0), 2
                )

                out_path = save_dir / f'{frame_id}.png'
                cv2.imwrite(str(out_path), image)
                logger.info(f'Saved: {out_path}')
                sample_count += 1


if __name__ == '__main__':
    main()
