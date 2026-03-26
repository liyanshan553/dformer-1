import torch
import torch.nn as nn
import torch.nn.functional as F

from utils.init_func import init_weight
from utils.load_utils import load_pretrain
from functools import partial

from utils.engine.logger import get_logger
import warnings

# from mmcv.cnn import MODELS as MMCV_MODELS
# from mmcv.cnn.bricks.registry import ATTENTION as MMCV_ATTENTION
# from mmcv.utils import Registry

# MODELS = Registry('models', parent=MMCV_MODELS)
# ATTENTION = Registry('attention', parent=MMCV_ATTENTION)

# BACKBONES = MODELS
# NECKS = MODELS
# HEADS = MODELS
# LOSSES = MODELS
# SEGMENTORS = MODELS


def build_backbone(cfg):
    """Build backbone."""
    return BACKBONES.build(cfg)


def build_neck(cfg):
    """Build neck."""
    return NECKS.build(cfg)


def build_head(cfg):
    """Build head."""
    return HEADS.build(cfg)


def build_loss(cfg):
    """Build loss."""
    return LOSSES.build(cfg)


def build_segmentor(cfg, train_cfg=None, test_cfg=None):
    """Build segmentor."""
    if train_cfg is not None or test_cfg is not None:
        warnings.warn("train_cfg and test_cfg is deprecated, please specify them in model", UserWarning)
    assert cfg.get("train_cfg") is None or train_cfg is None, (
        "train_cfg specified in both outer field and model field "
    )
    assert cfg.get("test_cfg") is None or test_cfg is None, "test_cfg specified in both outer field and model field "
    return SEGMENTORS.build(cfg, default_args=dict(train_cfg=train_cfg, test_cfg=test_cfg))


logger = get_logger()


class EncoderDecoder(nn.Module):
    def __init__(
        self,
        cfg=None,
        criterion=nn.CrossEntropyLoss(reduction="none", ignore_index=255),
        norm_layer=nn.BatchNorm2d,
        syncbn=False,
    ):
        super(EncoderDecoder, self).__init__()
        self.norm_layer = norm_layer
        self.cfg = cfg
        self.decoder_requires_modal = False
        self.boundary_loss_weight = getattr(cfg, "boundary_loss_weight", 0.0)

        if cfg.backbone == "DFormer-Large":
            from .encoders.DFormer import DFormer_Large as backbone

            self.channels = [96, 192, 288, 576]
        elif cfg.backbone == "DFormer-Base":
            from .encoders.DFormer import DFormer_Base as backbone

            self.channels = [64, 128, 256, 512]
        elif cfg.backbone == "DFormer-Small":
            from .encoders.DFormer import DFormer_Small as backbone

            self.channels = [64, 128, 256, 512]
        elif cfg.backbone == "DFormer-Tiny":
            from .encoders.DFormer import DFormer_Tiny as backbone

            self.channels = [32, 64, 128, 256]

        elif cfg.backbone == "DFormerv2_L":
            from .encoders.DFormerv2 import DFormerv2_L as backbone

            self.channels = [112, 224, 448, 640]
        elif cfg.backbone == "DFormerv2_B":
            from .encoders.DFormerv2 import DFormerv2_B as backbone

            self.channels = [80, 160, 320, 512]
        elif cfg.backbone == "DFormerv2_S":
            from .encoders.DFormerv2 import DFormerv2_S as backbone

            self.channels = [64, 128, 256, 512]
        else:
            raise NotImplementedError

        if syncbn:
            norm_cfg = dict(type="SyncBN", requires_grad=True)
        else:
            norm_cfg = dict(type="BN", requires_grad=True)

        if cfg.drop_path_rate is not None:
            self.backbone = backbone(drop_path_rate=cfg.drop_path_rate, norm_cfg=norm_cfg)
        else:
            self.backbone = backbone(drop_path_rate=0.1, norm_cfg=norm_cfg)

        self.aux_head = None

        if cfg.decoder == "MLPDecoder":
            logger.info("Using MLP Decoder")
            from .decoders.MLPDecoder import DecoderHead

            self.decode_head = DecoderHead(
                in_channels=self.channels,
                num_classes=cfg.num_classes,
                norm_layer=norm_layer,
                embed_dim=cfg.decoder_embed_dim,
            )

        elif cfg.decoder == "ham":
            logger.info("Using Ham Decoder")
            print(cfg.num_classes)
            from .decoders.ham_head import LightHamHead as DecoderHead

            # from mmseg.models.decode_heads.ham_head import LightHamHead as DecoderHead
            self.decode_head = DecoderHead(
                in_channels=self.channels[1:],
                num_classes=cfg.num_classes,
                in_index=[1, 2, 3],
                norm_cfg=norm_cfg,
                channels=cfg.decoder_embed_dim,
            )
            from .decoders.fcnhead import FCNHead

            if cfg.aux_rate != 0:
                self.aux_index = 2
                self.aux_rate = cfg.aux_rate
                print("aux rate is set to", str(self.aux_rate))
                self.aux_head = FCNHead(self.channels[2], cfg.num_classes, norm_layer=norm_layer)

        elif cfg.decoder == "ham_detail":
            logger.info("Using Ham Detail Decoder")
            from .decoders.ham_detail_head import LightHamDetailHead as DecoderHead

            self.decoder_requires_modal = True
            self.decode_head = DecoderHead(
                in_channels=self.channels,
                in_index=[0, 1, 2, 3],
                num_classes=cfg.num_classes,
                norm_cfg=norm_cfg,
                channels=cfg.decoder_embed_dim,
                ham_channels=cfg.decoder_embed_dim,
                detail_channels=getattr(cfg, "detail_channels", max(cfg.decoder_embed_dim // 4, 64)),
            )

        elif cfg.decoder == "UPernet":
            logger.info("Using Upernet Decoder")
            from .decoders.UPernet import UPerHead

            self.decode_head = UPerHead(
                in_channels=self.channels, num_classes=cfg.num_classes, norm_layer=norm_layer, channels=512
            )
            from .decoders.fcnhead import FCNHead

            self.aux_index = 2
            self.aux_rate = 0.4
            self.aux_head = FCNHead(self.channels[2], cfg.num_classes, norm_layer=norm_layer)

        elif cfg.decoder == "deeplabv3+":
            logger.info("Using Decoder: DeepLabV3+")
            from .decoders.deeplabv3plus import DeepLabV3Plus as Head

            self.decode_head = Head(in_channels=self.channels, num_classes=cfg.num_classes, norm_layer=norm_layer)
            from .decoders.fcnhead import FCNHead

            self.aux_index = 2
            self.aux_rate = 0.4
            self.aux_head = FCNHead(self.channels[2], cfg.num_classes, norm_layer=norm_layer)
        elif cfg.decoder == "nl":
            logger.info("Using Decoder: nl+")
            from .decoders.nl_head import NLHead as Head

            self.decode_head = Head(
                in_channels=self.channels[1:],
                in_index=[1, 2, 3],
                num_classes=cfg.num_classes,
                norm_cfg=norm_cfg,
                channels=512,
            )
            from .decoders.fcnhead import FCNHead

            self.aux_index = 2
            self.aux_rate = 0.4
            self.aux_head = FCNHead(self.channels[2], cfg.num_classes, norm_layer=norm_layer)

        else:
            logger.info("No decoder(FCN-32s)")
            from .decoders.fcnhead import FCNHead

            self.decode_head = FCNHead(
                in_channels=self.channels[-1], kernel_size=3, num_classes=cfg.num_classes, norm_layer=norm_layer
            )

        self.criterion = criterion
        if self.criterion:
            self.init_weights(cfg, pretrained=cfg.pretrained_model)

    def init_weights(self, cfg, pretrained=None):
        if pretrained:
            logger.info("Loading pretrained model: {}".format(pretrained))
            self.backbone.init_weights(pretrained=pretrained)
        logger.info("Initing weights ...")
        init_weight(
            self.decode_head,
            nn.init.kaiming_normal_,
            self.norm_layer,
            cfg.bn_eps,
            cfg.bn_momentum,
            mode="fan_in",
            nonlinearity="relu",
        )
        if self.aux_head:
            init_weight(
                self.aux_head,
                nn.init.kaiming_normal_,
                self.norm_layer,
                cfg.bn_eps,
                cfg.bn_momentum,
                mode="fan_in",
                nonlinearity="relu",
            )

    def encode_decode(self, rgb, modal_x):
        """Encode images with backbone and decode into a semantic segmentation
        map of the same size as input."""
        orisize = rgb.shape
        # print('builder',rgb.shape,modal_x.shape)
        x = self.backbone(rgb, modal_x)
        if len(x) == 2:  # if output is (rgb,depth) only use rgb
            x = x[0]
        boundary_logits = None
        if self.decoder_requires_modal:
            out = self.decode_head(x, modal_x)
        else:
            out = self.decode_head(x)
        if isinstance(out, tuple):
            out, boundary_logits = out
        out = F.interpolate(out, size=orisize[-2:], mode="bilinear", align_corners=False)
        if boundary_logits is not None:
            boundary_logits = F.interpolate(boundary_logits, size=orisize[-2:], mode="bilinear", align_corners=False)
        if self.aux_head:
            aux_fm = self.aux_head(x[0][self.aux_index])
            aux_fm = F.interpolate(aux_fm, size=orisize[2:], mode="bilinear", align_corners=False)
            return out, aux_fm, boundary_logits
        return out, None, boundary_logits

    def _build_boundary_target(self, label):
        valid = label != self.cfg.background
        boundary = torch.zeros_like(label, dtype=torch.bool)

        diff_down = valid[:, 1:, :] & valid[:, :-1, :] & (label[:, 1:, :] != label[:, :-1, :])
        diff_right = valid[:, :, 1:] & valid[:, :, :-1] & (label[:, :, 1:] != label[:, :, :-1])

        boundary[:, 1:, :] = boundary[:, 1:, :] | diff_down
        boundary[:, :-1, :] = boundary[:, :-1, :] | diff_down
        boundary[:, :, 1:] = boundary[:, :, 1:] | diff_right
        boundary[:, :, :-1] = boundary[:, :, :-1] | diff_right

        boundary = boundary.float().unsqueeze(1)
        valid = valid.unsqueeze(1)
        return boundary, valid

    def forward(self, rgb, modal_x=None, label=None):
        # print('builder',rgb.shape,modal_x.shape)
        out, aux_fm, boundary_logits = self.encode_decode(rgb, modal_x)
        if label is not None:
            loss = self.criterion(out, label.long())[label.long() != self.cfg.background].mean()
            if aux_fm is not None:
                loss += (
                    self.aux_rate * self.criterion(aux_fm, label.long())[label.long() != self.cfg.background].mean()
                )
            if boundary_logits is not None and self.boundary_loss_weight > 0:
                boundary_target, valid_mask = self._build_boundary_target(label.long())
                boundary_loss = F.binary_cross_entropy_with_logits(boundary_logits, boundary_target, reduction="none")
                loss += self.boundary_loss_weight * boundary_loss[valid_mask].mean()
            return loss
        return out
