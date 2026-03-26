import torch
import torch.nn as nn
import torch.nn.functional as F
from mmcv.cnn import ConvModule

from mmseg.ops import resize

from .decode_head import BaseDecodeHead
from .ham_head import Hamburger


class SobelEdgeEncoder(nn.Module):
    def __init__(self, out_channels, norm_cfg=None, act_cfg=dict(type="ReLU")):
        super().__init__()
        kernel_x = torch.tensor([[1.0, 0.0, -1.0], [2.0, 0.0, -2.0], [1.0, 0.0, -1.0]], dtype=torch.float32)
        kernel_y = torch.tensor([[1.0, 2.0, 1.0], [0.0, 0.0, 0.0], [-1.0, -2.0, -1.0]], dtype=torch.float32)
        self.register_buffer("weight_x", kernel_x.view(1, 1, 3, 3), persistent=False)
        self.register_buffer("weight_y", kernel_y.view(1, 1, 3, 3), persistent=False)
        self.proj = nn.Sequential(
            ConvModule(3, out_channels, 3, padding=1, norm_cfg=norm_cfg, act_cfg=act_cfg),
            ConvModule(out_channels, out_channels, 3, padding=1, norm_cfg=norm_cfg, act_cfg=act_cfg),
        )

    def forward(self, depth):
        if depth is None:
            raise ValueError("ham_detail decoder requires modal_x for depth-guided detail compensation.")
        if depth.dim() != 4:
            raise ValueError(f"Expected depth tensor with shape [B, C, H, W], got {tuple(depth.shape)}")
        depth = depth[:, :1]
        grad_x = F.conv2d(depth, self.weight_x, padding=1)
        grad_y = F.conv2d(depth, self.weight_y, padding=1)
        grad_mag = torch.sqrt(grad_x.pow(2) + grad_y.pow(2) + 1e-6)
        edge = torch.cat([grad_x.abs(), grad_y.abs(), grad_mag], dim=1)
        return self.proj(edge)


class LightHamDetailHead(BaseDecodeHead):
    def __init__(self, ham_channels=512, detail_channels=128, ham_kwargs=dict(), **kwargs):
        super().__init__(input_transform="multiple_select", **kwargs)
        if len(self.in_channels) != 4:
            raise ValueError("ham_detail decoder expects four backbone stages [c1, c2, c3, c4].")

        self.ham_channels = ham_channels
        self.detail_channels = detail_channels

        self.squeeze = ConvModule(
            sum(self.in_channels[1:]),
            self.ham_channels,
            1,
            conv_cfg=self.conv_cfg,
            norm_cfg=self.norm_cfg,
            act_cfg=self.act_cfg,
        )
        self.hamburger = Hamburger(ham_channels, ham_kwargs, **kwargs)
        self.align = ConvModule(
            self.ham_channels,
            self.channels,
            1,
            conv_cfg=self.conv_cfg,
            norm_cfg=self.norm_cfg,
            act_cfg=self.act_cfg,
        )

        self.detail_proj = nn.Sequential(
            ConvModule(
                self.in_channels[0] + self.in_channels[1],
                self.detail_channels,
                1,
                conv_cfg=self.conv_cfg,
                norm_cfg=self.norm_cfg,
                act_cfg=self.act_cfg,
            ),
            ConvModule(
                self.detail_channels,
                self.detail_channels,
                3,
                padding=1,
                conv_cfg=self.conv_cfg,
                norm_cfg=self.norm_cfg,
                act_cfg=self.act_cfg,
            ),
        )
        self.depth_edge_encoder = SobelEdgeEncoder(self.detail_channels, norm_cfg=self.norm_cfg, act_cfg=self.act_cfg)
        self.gate = nn.Sequential(
            ConvModule(
                self.detail_channels * 2,
                self.detail_channels,
                3,
                padding=1,
                conv_cfg=self.conv_cfg,
                norm_cfg=self.norm_cfg,
                act_cfg=self.act_cfg,
            ),
            nn.Conv2d(self.detail_channels, self.detail_channels, kernel_size=1),
        )
        self.compensate = ConvModule(
            self.detail_channels,
            self.channels,
            1,
            conv_cfg=self.conv_cfg,
            norm_cfg=self.norm_cfg,
            act_cfg=self.act_cfg,
        )
        self.boundary_head = nn.Sequential(
            ConvModule(
                self.detail_channels,
                self.detail_channels,
                3,
                padding=1,
                conv_cfg=self.conv_cfg,
                norm_cfg=self.norm_cfg,
                act_cfg=self.act_cfg,
            ),
            nn.Conv2d(self.detail_channels, 1, kernel_size=1),
        )

    def forward(self, inputs, modal_x):
        c1, c2, c3, c4 = self._transform_inputs(inputs)

        semantic_levels = [
            c2,
            resize(c3, size=c2.shape[2:], mode="bilinear", align_corners=self.align_corners),
            resize(c4, size=c2.shape[2:], mode="bilinear", align_corners=self.align_corners),
        ]
        semantic_feat = self.squeeze(torch.cat(semantic_levels, dim=1))
        semantic_feat = self.hamburger(semantic_feat)
        decoder_feat = self.align(semantic_feat)

        detail_size = decoder_feat.shape[2:]
        detail_feat = torch.cat(
            [
                resize(c1, size=detail_size, mode="bilinear", align_corners=self.align_corners),
                resize(c2, size=detail_size, mode="bilinear", align_corners=self.align_corners),
            ],
            dim=1,
        )
        detail_feat = self.detail_proj(detail_feat)

        depth_edge_feat = self.depth_edge_encoder(modal_x)
        depth_edge_feat = resize(depth_edge_feat, size=detail_size, mode="bilinear", align_corners=self.align_corners)

        gate = torch.sigmoid(self.gate(torch.cat([detail_feat, depth_edge_feat], dim=1)))
        compensated_detail = gate * detail_feat

        decoder_feat = decoder_feat + self.compensate(compensated_detail)
        seg_logit = self.cls_seg(decoder_feat)
        boundary_logit = self.boundary_head(detail_feat)
        return seg_logit, boundary_logit
