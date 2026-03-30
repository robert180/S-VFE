import os
import pickle
import argparse
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

def corners_bev_from_box7(box7):
    box7 = np.asarray(box7).reshape(-1)
    x, y, z, dx, dy, dz, yaw = box7[:7]
    c, s = np.cos(yaw), np.sin(yaw)
    hx, hy = dx / 2.0, dy / 2.0
    corners = np.array([
        [ hx,  hy],
        [ hx, -hy],
        [-hx, -hy],
        [-hx,  hy]
    ], dtype=np.float32)
    R = np.array([[c, -s], [s, c]], dtype=np.float32)
    bev = corners @ R.T
    bev[:, 0] += x
    bev[:, 1] += y
    return bev

def remap_lidar_path(lidar_path, lidar_root):
    if lidar_path is None:
        return None
    if os.path.exists(lidar_path):
        return lidar_path

    old_root = '/root/data/nuscenes'
    if lidar_path.startswith(old_root):
        new_path = lidar_root + lidar_path[len(old_root):]
        if os.path.exists(new_path):
            return new_path

    if not os.path.isabs(lidar_path):
        new_path = os.path.join(lidar_root, lidar_path)
        if os.path.exists(new_path):
            return new_path

    return None

def load_token_to_lidar(info_pkl, lidar_root):
    with open(info_pkl, 'rb') as f:
        infos_data = pickle.load(f)

    infos = infos_data['infos'] if isinstance(infos_data, dict) and 'infos' in infos_data else infos_data
    token_to_path = {}

    for info in infos:
        token = info.get('token', None)
        lidar_path = info.get('lidar_path', None)
        if token is None or lidar_path is None:
            continue
        full_path = remap_lidar_path(lidar_path, lidar_root)
        if full_path is not None:
            token_to_path[token] = full_path

    return token_to_path

def draw_bev(points_xy, boxes7, scores, labels, out_path, score_thr=0.3, max_draw=200):
    plt.figure(figsize=(8, 8), dpi=180)
    plt.scatter(points_xy[:, 0], points_xy[:, 1], s=0.15)

    if boxes7 is not None and len(boxes7) > 0:
        boxes7 = np.asarray(boxes7)
        scores = np.asarray(scores) if scores is not None else np.ones(len(boxes7))
        labels = np.asarray(labels) if labels is not None else None

        keep = scores >= score_thr
        boxes7 = boxes7[keep]
        scores = scores[keep]
        if labels is not None:
            labels = labels[keep]

        if len(boxes7) > max_draw:
            order = np.argsort(-scores)[:max_draw]
            boxes7 = boxes7[order]
            scores = scores[order]
            if labels is not None:
                labels = labels[order]

        for i, b in enumerate(boxes7):
            bev = corners_bev_from_box7(b)
            xs = np.r_[bev[:, 0], bev[0, 0]]
            ys = np.r_[bev[:, 1], bev[0, 1]]
            plt.plot(xs, ys, linewidth=1.0)
            txt = f'{scores[i]:.2f}' if labels is None else f'{labels[i]}:{scores[i]:.2f}'
            plt.text(bev[0, 0], bev[0, 1], txt, fontsize=6)

    plt.axis('equal')
    plt.xlabel('x (m)')
    plt.ylabel('y (m)')
    plt.title('BEV: points + pred boxes')
    os.makedirs(os.path.dirname(out_path), exist_ok=True)
    plt.savefig(out_path, bbox_inches='tight')
    plt.close()

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--result_pkl', required=True)
    parser.add_argument('--info_pkl', required=True)
    parser.add_argument('--lidar_root', required=True)
    parser.add_argument('--out_dir', required=True)
    parser.add_argument('--num_features', type=int, default=5)
    parser.add_argument('--score_thr', type=float, default=0.3)
    parser.add_argument('--max_frames', type=int, default=50)
    args = parser.parse_args()

    with open(args.result_pkl, 'rb') as f:
        results = pickle.load(f)

    token_to_lidar = load_token_to_lidar(args.info_pkl, args.lidar_root)

    rendered = 0
    skipped = 0

    for idx, item in enumerate(results):
        meta = item.get('metadata', {})
        token = meta.get('token', None)

        if token is None or token not in token_to_lidar:
            skipped += 1
            continue

        lidar_path = token_to_lidar[token]
        if not os.path.exists(lidar_path):
            skipped += 1
            continue

        pts = np.fromfile(lidar_path, dtype=np.float32).reshape(-1, args.num_features)
        points_xy = pts[:, :2]

        out_png = os.path.join(args.out_dir, f'{idx:06d}_{token[:8]}_bev.png')
        draw_bev(
            points_xy,
            item.get('boxes_lidar', None),
            item.get('score', None),
            item.get('name', None),
            out_png,
            score_thr=args.score_thr
        )
        rendered += 1

        if rendered % 20 == 0:
            print(f'rendered={rendered}, skipped={skipped}', flush=True)

        if args.max_frames > 0 and rendered >= args.max_frames:
            break

    print(f'done. rendered={rendered}, skipped={skipped}, out_dir={args.out_dir}', flush=True)

if __name__ == '__main__':
    main()
