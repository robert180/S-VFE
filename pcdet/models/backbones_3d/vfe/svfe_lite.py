import torch
import torch.nn as nn

from .vfe_template import VFETemplate


class SVFELite(VFETemplate):
    def __init__(self, model_cfg, num_point_features, voxel_size, point_cloud_range, **kwargs):
        super().__init__(model_cfg=model_cfg)

        self.num_point_features = num_point_features
        self.voxel_x, self.voxel_y, self.voxel_z = voxel_size
        self.x_offset = self.voxel_x / 2 + point_cloud_range[0]
        self.y_offset = self.voxel_y / 2 + point_cloud_range[1]
        self.z_offset = self.voxel_z / 2 + point_cloud_range[2]

        in_channels = num_point_features + 3 + 3   # raw + cluster_offset + center_offset
        out_channels = self.model_cfg.get('OUT_CHANNELS', 32)

        self.mlp = nn.Sequential(
            nn.Linear(in_channels, out_channels, bias=False),
            nn.BatchNorm1d(out_channels),
            nn.ReLU(),
            nn.Linear(out_channels, out_channels, bias=False),
            nn.BatchNorm1d(out_channels),
            nn.ReLU()
        )
        self.out_channels = out_channels

    def get_output_feature_dim(self):
        return self.out_channels

    def forward(self, batch_dict, **kwargs):
        voxels, voxel_num_points, coords = batch_dict['voxels'], batch_dict['voxel_num_points'], batch_dict['voxel_coords']
        # voxels: [N, T, C]
        points_mean = voxels[:, :, :3].sum(dim=1, keepdim=True) / voxel_num_points.type_as(voxels).view(-1, 1, 1)

        cluster_offset = voxels[:, :, :3] - points_mean

        center_x = coords[:, 3].to(voxels.dtype).unsqueeze(1) * self.voxel_x + self.x_offset
        center_y = coords[:, 2].to(voxels.dtype).unsqueeze(1) * self.voxel_y + self.y_offset
        center_z = coords[:, 1].to(voxels.dtype).unsqueeze(1) * self.voxel_z + self.z_offset
        centers = torch.stack((center_x, center_y, center_z), dim=-1)

        center_offset = voxels[:, :, :3] - centers

        features = torch.cat([voxels, cluster_offset, center_offset], dim=-1)  # [N, T, C+6]

        mask = torch.arange(voxels.shape[1], device=voxels.device)[None, :] < voxel_num_points[:, None]
        features = features * mask.unsqueeze(-1).type_as(features)

        N, T, C = features.shape
        features = features.view(N * T, C)
        features = self.mlp(features)
        features = features.view(N, T, -1)

        features = features * mask.unsqueeze(-1).type_as(features)
        voxel_features = features.max(dim=1)[0]

        batch_dict['voxel_features'] = voxel_features
        return batch_dict