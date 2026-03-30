import os, json, argparse
from pathlib import Path
from nuscenes.nuscenes import NuScenes
from nuscenes.eval.detection.data_classes import DetectionBox
from nuscenes.utils.geometry_utils import BoxVisibility

# 不同 devkit 版本 render API 不同，做两套兼容
def render_one(nusc, sample_token, out_path, boxes, score_thr, cam):
    # 尝试新接口
    try:
        from nuscenes.eval.detection.render import render_sample
        return render_sample(
            nusc,
            sample_token,
            box_vis_level=BoxVisibility.ANY,
            out_path=str(out_path),
            verbose=False,
            pred_boxes=boxes,
            pred_score_thr=score_thr,
            pred_class_names=None,
            render_curves=False,
            sensor_modality='camera',
            camera_channel=cam
        )
    except Exception:
        pass

    # 尝试旧接口：用 NuScenes 自带的 render_sample_data + 手动画框（退化：只保存原图）
    sd_token = nusc.get('sample', sample_token)['data'][cam]
    # 这一步会保存带 GT 的图；为确保不报错，这里只保存原图
    nusc.render_sample_data(sd_token, out_path=str(out_path), with_anns=False)

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--dataroot', type=str, required=True)
    ap.add_argument('--version', type=str, required=True)  # v1.0-mini / v1.0-trainval
    ap.add_argument('--results', type=str, required=True)  # results_nusc.json
    ap.add_argument('--out_dir', type=str, required=True)
    ap.add_argument('--num', type=int, default=50)
    ap.add_argument('--cameras', type=str, default="CAM_FRONT")
    ap.add_argument('--score_thr', type=float, default=0.25)
    args = ap.parse_args()

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    nusc = NuScenes(version=args.version, dataroot=args.dataroot, verbose=True)

    results = json.load(open(args.results, 'r'))
    preds = results['results']  # {sample_token: [boxes...]}

    cams = [c.strip() for c in args.cameras.split(",") if c.strip()]
    samples = list(nusc.sample)

    saved = 0
    for s in samples:
        sample_token = s['token']
        if sample_token not in preds:
            continue

        boxes = []
        for r in preds[sample_token]:
            name = r.get('detection_name', r.get('name', None))
            score = r.get('detection_score', r.get('score', None))
            if name is None or score is None:
                continue
            boxes.append(DetectionBox(
                sample_token=sample_token,
                translation=r['translation'],
                size=r['size'],
                rotation=r['rotation'],
                velocity=r.get('velocity', [0.0, 0.0]),
                detection_name=name,
                detection_score=float(score),
                attribute_name=r.get('attribute_name', '')
            ))

        for cam in cams:
            fn = out_dir / f"{saved:06d}_{sample_token}_{cam}.png"
            render_one(nusc, sample_token, fn, boxes, args.score_thr, cam)

        saved += 1
        if saved >= args.num:
            break

    print(f"Saved {saved} samples x {len(cams)} views to: {out_dir}")

if __name__ == "__main__":
    main()
