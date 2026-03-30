#!/usr/bin/env python3
"""
KITTI数据集.pkl信息文件生成脚本
独立运行，不依赖OpenPCDet的完整代码
Usage: python kitti_creat_data.py --data_path /root/autodl-tmp/KITTI
"""

import os
import sys
import pickle
import argparse
import numpy as np
from pathlib import Path
from typing import Dict, List, Tuple, Optional
import warnings

# 忽略一些警告
warnings.filterwarnings('ignore')

# ========== 配置类 ==========
class KITTIInfoGenerator:
    """KITTI数据集信息文件生成器"""
    
    def __init__(self, root_path: str, split: str = 'train'):
        """
        初始化KITTI信息生成器
        
        Args:
            root_path: KITTI数据集根目录，应包含training和testing文件夹
            split: 数据集划分，'train', 'val', 'trainval', 'test'
        """
        self.root_path = Path(root_path)
        self.split = split
        
        # 设置路径
        self.training_path = self.root_path / 'training'
        self.testing_path = self.root_path / 'testing'
        self.imageset_path = self.root_path / 'ImageSets'
        
        # 检查目录是否存在
        if not self.training_path.exists():
            raise FileNotFoundError(f"Training directory not found: {self.training_path}")
        
        # 创建ImageSets目录（如果不存在）
        self.imageset_path.mkdir(parents=True, exist_ok=True)
        
        # 获取样本列表
        self.sample_ids = self._get_sample_ids()
        
    def _get_sample_ids(self) -> List[str]:
        """获取指定split的样本ID列表"""
        # 如果ImageSets文件存在，从中读取
        imageset_file = self.imageset_path / f'{self.split}.txt'
        
        if imageset_file.exists():
            with open(imageset_file, 'r') as f:
                sample_ids = [line.strip() for line in f.readlines() if line.strip()]
            print(f"Loaded {len(sample_ids)} samples from {imageset_file}")
            return sample_ids
        
        # 否则从training/image_2目录获取所有样本
        print(f"ImageSets file not found: {imageset_file}")
        print("Generating from training/image_2 directory...")
        
        image_dir = self.training_path / 'image_2'
        if not image_dir.exists():
            raise FileNotFoundError(f"Image directory not found: {image_dir}")
        
        # 获取所有png文件的名称（去除扩展名）
        sample_ids = [f.stem for f in image_dir.glob('*.png')]
        sample_ids.sort()
        
        # 如果是train/val，进行划分
        if self.split in ['train', 'val']:
            total = len(sample_ids)
            train_count = int(total * 0.8)
            
            if self.split == 'train':
                sample_ids = sample_ids[:train_count]
            else:  # val
                sample_ids = sample_ids[train_count:]
        
        print(f"Generated {len(sample_ids)} samples for split '{self.split}'")
        
        # 保存到ImageSets文件
        with open(imageset_file, 'w') as f:
            for sid in sample_ids:
                f.write(f"{sid}\n")
        
        return sample_ids
    
    def _read_calib(self, sample_id: str, is_test: bool = False) -> Dict:
        """读取相机标定文件"""
        if is_test:
            calib_path = self.testing_path / 'calib' / f'{sample_id}.txt'
        else:
            calib_path = self.training_path / 'calib' / f'{sample_id}.txt'
        
        if not calib_path.exists():
            return {}
        
        with open(calib_path, 'r') as f:
            lines = f.readlines()
        
        calib_dict = {}
        for line in lines:
            if ':' in line:
                key, value = line.split(':', 1)
                values = [float(x) for x in value.split()]
                
                # 根据数组大小决定reshape形状
                # KITTI标定文件格式:
                # P0-P3: 3x4 投影矩阵 (12个元素)
                # R0_rect: 3x3 旋转矩阵 (9个元素)
                # Tr_velo_to_cam: 3x4 变换矩阵 (12个元素)
                # Tr_imu_to_velo: 3x4 变换矩阵 (12个元素)
                
                if len(values) == 12:
                    # 3x4 矩阵
                    calib_dict[key] = np.array(values).reshape(3, 4)
                elif len(values) == 9:
                    # 3x3 矩阵，补齐为3x4
                    mat = np.array(values).reshape(3, 3)
                    # 添加第4列全0
                    calib_dict[key] = np.hstack([mat, np.zeros((3, 1))])
                else:
                    # 其他情况，直接存储为数组
                    print(f"  Warning: {key} has {len(values)} values, storing as array")
                    calib_dict[key] = np.array(values)
        
        return calib_dict
    
    def _read_label(self, sample_id: str) -> List[Dict]:
        """读取标签文件"""
        label_path = self.training_path / 'label_2' / f'{sample_id}.txt'
        
        if not label_path.exists():
            return []
        
        labels = []
        with open(label_path, 'r') as f:
            for line in f.readlines():
                parts = line.strip().split()
                if len(parts) < 15:
                    continue
                
                label_dict = {
                    'name': parts[0],
                    'truncated': float(parts[1]),
                    'occluded': int(parts[2]),
                    'alpha': float(parts[3]),
                    'bbox': [float(parts[4]), float(parts[5]), float(parts[6]), float(parts[7])],
                    'dimensions': [float(parts[8]), float(parts[9]), float(parts[10])],
                    'location': [float(parts[11]), float(parts[12]), float(parts[13])],
                    'rotation_y': float(parts[14])
                }
                labels.append(label_dict)
        
        return labels
    
    def _get_image_info(self, sample_id: str, is_test: bool = False) -> Dict:
        """获取图像信息"""
        if is_test:
            img_path = self.testing_path / 'image_2' / f'{sample_id}.png'
        else:
            img_path = self.training_path / 'image_2' / f'{sample_id}.png'
        
        if not img_path.exists():
            return {'image_path': str(img_path), 'image_shape': [0, 0, 0]}
        
        # 使用PIL获取图像尺寸
        try:
            from PIL import Image
            img = Image.open(img_path)
            width, height = img.size
            return {
                'image_path': str(img_path),
                'image_shape': [height, width, 3]  # [H, W, C]
            }
        except:
            return {
                'image_path': str(img_path),
                'image_shape': [0, 0, 0]
            }
    
    def _get_pointcloud_info(self, sample_id: str, is_test: bool = False) -> Dict:
        """获取点云信息"""
        if is_test:
            pc_path = self.testing_path / 'velodyne' / f'{sample_id}.bin'
        else:
            pc_path = self.training_path / 'velodyne' / f'{sample_id}.bin'
        
        if not pc_path.exists():
            return {'point_cloud_path': str(pc_path), 'num_points': 0}
        
        # 获取点云数量（不加载全部数据）
        try:
            # 每个点4个float (x, y, z, intensity)
            file_size = os.path.getsize(pc_path)
            num_points = file_size // (4 * 4)  # 4 bytes per float * 4 values
            return {
                'point_cloud_path': str(pc_path),
                'num_points': num_points
            }
        except:
            return {
                'point_cloud_path': str(pc_path),
                'num_points': 0
            }
    
    def generate_infos(self) -> List[Dict]:
        """生成所有样本的信息"""
        print(f"\nGenerating infos for {len(self.sample_ids)} samples...")
        
        infos = []
        error_count = 0
        for i, sample_id in enumerate(self.sample_ids):
            if (i + 1) % 100 == 0:
                print(f"  Processed {i + 1}/{len(self.sample_ids)} samples (errors: {error_count})")
            
            try:
                # 判断是否是测试集
                is_test = (self.split == 'test')
                
                # 获取各部分信息
                calib = self._read_calib(sample_id, is_test)
                labels = self._read_label(sample_id) if not is_test else []
                img_info = self._get_image_info(sample_id, is_test)
                pc_info = self._get_pointcloud_info(sample_id, is_test)
                
                # 构建信息字典
                info = {
                    'frame_id': sample_id,
                    'image': img_info,
                    'point_cloud': pc_info,
                    'calib': calib,
                    'annos': {
                        'name': [l['name'] for l in labels],
                        'truncated': [l['truncated'] for l in labels],
                        'occluded': [l['occluded'] for l in labels],
                        'alpha': [l['alpha'] for l in labels],
                        'bbox': [l['bbox'] for l in labels],
                        'dimensions': [l['dimensions'] for l in labels],
                        'location': [l['location'] for l in labels],
                        'rotation_y': [l['rotation_y'] for l in labels]
                    } if labels else {}
                }
                
                infos.append(info)
                
            except Exception as e:
                error_count += 1
                if error_count <= 5:  # 只显示前5个错误
                    print(f"  Error processing sample {sample_id}: {e}")
                continue
        
        print(f"✓ Generated infos for {len(infos)} samples (errors: {error_count})")
        return infos
    
    def save_infos(self, infos: List[Dict], output_path: Optional[str] = None):
        """保存信息到.pkl文件"""
        if output_path is None:
            output_path = self.root_path / f'kitti_infos_{self.split}.pkl'
        else:
            output_path = Path(output_path)
        
        # 保存为pickle文件
        with open(output_path, 'wb') as f:
            pickle.dump(infos, f, protocol=pickle.HIGHEST_PROTOCOL)
        
        print(f"\n✓ Saved infos to: {output_path}")
        print(f"  File size: {output_path.stat().st_size / 1024 / 1024:.2f} MB")
        
        return output_path


def main():
    """主函数"""
    parser = argparse.ArgumentParser(description='Generate KITTI dataset .pkl info files')
    parser.add_argument('--data_path', type=str, required=True,
                        help='Path to KITTI dataset root directory')
    parser.add_argument('--splits', type=str, nargs='+', default=['train', 'val'],
                        help='Dataset splits to generate (default: train val)')
    parser.add_argument('--output_dir', type=str, default=None,
                        help='Output directory for .pkl files (default: data_path)')
    parser.add_argument('--generate_gt_db', action='store_true',
                        help='Generate GT database for data augmentation')
    parser.add_argument('--use_road_plane', action='store_true',
                        help='Use road plane information (not implemented)')
    
    args = parser.parse_args()
    
    # 检查数据路径
    data_path = Path(args.data_path)
    if not data_path.exists():
        print(f"Error: Data path not found: {data_path}")
        sys.exit(1)
    
    print("="*60)
    print("KITTI Dataset PKL Generator")
    print("="*60)
    print(f"Data path: {data_path}")
    print(f"Splits: {args.splits}")
    print(f"Generate GT DB: {args.generate_gt_db}")
    print()
    
    # 生成每个split的信息文件
    for split in args.splits:
        try:
            print("\n" + "="*60)
            print(f"Processing split: {split}")
            print("="*60)
            
            # 生成信息
            generator = KITTIInfoGenerator(str(data_path), split)
            infos = generator.generate_infos()
            
            if len(infos) == 0:
                print(f"Warning: No samples generated for split {split}")
                continue
            
            # 保存信息
            if args.output_dir:
                output_path = Path(args.output_dir) / f'kitti_infos_{split}.pkl'
                output_path.parent.mkdir(parents=True, exist_ok=True)
            else:
                output_path = data_path / f'kitti_infos_{split}.pkl'
            
            generator.save_infos(infos, output_path)
            
            print(f"✓ Successfully generated {split} split infos")
                
        except Exception as e:
            print(f"Error processing split {split}: {e}")
            import traceback
            traceback.print_exc()
            continue
    
    print("\n" + "="*60)
    print("✓ All done!")
    print("="*60)


if __name__ == '__main__':
    main()