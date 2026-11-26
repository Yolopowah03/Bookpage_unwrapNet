"""The network: photo -> B-spline control points of the map, and output size.

  backbone   ImageNet CNN, input (rows, cols) -> features at stride 32
  grid head  a few convolutions, 2 numbers per feature cell: how far each
             control point moves from the identity map. The last layer starts
             at zero, so an untrained network returns the crop unchanged
  size head  global pooling and two layers: log(output size / box size)
  decoder    fixed B-spline layer, controls -> dense map, no weights

Everything up to the controls is plain conv/BN/ReLU/pooling/resize, which
exports to ONNX and TFLite. The decoder and the warp stay outside the export.
"""
import torch
import torch.nn.functional as F
import torchvision

from bspline import BSplineDecoder, identity_controls


def make_backbone(name, pretrained=True):
    """Feature extractor at stride 32 and its number of channels."""
    if name in ("resnet18", "resnet34", "resnet50"):
        weights = "DEFAULT" if pretrained else None
        net = getattr(torchvision.models, name)(weights=weights)
        body = torch.nn.Sequential(net.conv1, net.bn1, net.relu, net.maxpool,
                                   net.layer1, net.layer2, net.layer3, net.layer4)
        return body, net.fc.in_features
    if name == "mobilenet_v3_large":
        net = torchvision.models.mobilenet_v3_large(weights="DEFAULT" if pretrained else None)
        return net.features, 960
    raise ValueError(f"unknown backbone {name}")


def conv_bn_relu(cin, cout):
    return torch.nn.Sequential(torch.nn.Conv2d(cin, cout, 3, padding=1, bias=False),
                               torch.nn.BatchNorm2d(cout), torch.nn.ReLU(inplace=True))


class BookpageUnwrapNet(torch.nn.Module):

    def __init__(self, backbone="resnet18", ctrl_grid=(16, 12), out_grid=(97, 65), pretrained=True,
                 head_channels=256):
        super().__init__()
        self.ctrl_grid = tuple(ctrl_grid)
        self.backbone, c = make_backbone(backbone, pretrained)
        self.grid_head = torch.nn.Sequential(conv_bn_relu(c, head_channels),
                                             conv_bn_relu(head_channels, head_channels),
                                             torch.nn.Conv2d(head_channels, 2, 1))
        torch.nn.init.zeros_(self.grid_head[-1].weight)
        torch.nn.init.zeros_(self.grid_head[-1].bias)
        self.size_head = torch.nn.Sequential(torch.nn.AdaptiveAvgPool2d(1), torch.nn.Flatten(),
                                             torch.nn.Linear(c, 128), torch.nn.ReLU(inplace=True),
                                             torch.nn.Linear(128, 2))
        self.register_buffer("ctrl_identity",
                             torch.tensor(identity_controls(ctrl_grid), dtype=torch.float32)[None])
        self.decoder = BSplineDecoder(ctrl_grid, out_grid)

    def controls(self, x):
        """(B, 3, H, W) normalized image -> controls (B, 2, Kh, Kw) in [-1, 1]
        coordinates of the input, and log output size (B, 2)."""
        f = self.backbone(x)
        delta = self.grid_head(f)
        if delta.shape[-2:] != self.ctrl_grid:
            delta = F.interpolate(delta, size=self.ctrl_grid, mode="bilinear", align_corners=True)
        return self.ctrl_identity + delta.float(), self.size_head(f).float()

    def forward(self, x):
        ctrl, log_size = self.controls(x)
        # the map is in fractions of the input: fp16 would cost ~1 px of a photo
        with torch.autocast(device_type=x.device.type, enabled=False):
            grid = self.decoder(ctrl.float())
        return {"ctrl": ctrl, "map": grid, "log_size": log_size}


def load_model(ckpt_path, device="cuda"):
    """A train.py checkpoint (best.pt / last.pt) as an eval-mode BookpageUnwrapNet,
    and its training config."""
    from common import LABEL_GRID
    ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    cfg = ckpt["config"]
    net = BookpageUnwrapNet(cfg["backbone"], tuple(cfg["ctrl_grid"]), LABEL_GRID, pretrained=False)
    net.load_state_dict(ckpt["model"])
    return net.to(device).eval(), cfg
