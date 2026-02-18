import torch
import torch.nn as nn
import torch.nn.functional as F
from torchvision.models import mobilenet_v2, MobileNet_V2_Weights


# ============================================================
# Projection Head (for contrastive loss)
# ============================================================
class ProjectionHead(nn.Module):
    def __init__(self, dim: int, proj_dim: int = 128):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(dim, dim),
            nn.LayerNorm(dim),
            nn.ReLU(inplace=True),
            nn.Linear(dim, proj_dim),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return F.normalize(self.net(x), dim=-1)


# ============================================================
# ConvNeXt Encoder Wrapper
# ============================================================

class MobileNetV2Encoder(nn.Module):
    def __init__(self, in_ch: int = 1, out_dim: int = 512, pretrained: bool = True):
        super().__init__()

        weights = MobileNet_V2_Weights.IMAGENET1K_V1 if pretrained else None
        model = mobilenet_v2(weights=weights)

        # ----------------------------
        # Modify first conv (RGB → grayscale or multi-channel)
        # ----------------------------
        old_conv = model.features[0][0]  # Conv2d(3 → 32)
        new_conv = nn.Conv2d(
            in_ch,
            old_conv.out_channels,
            kernel_size=old_conv.kernel_size,
            stride=old_conv.stride,
            padding=old_conv.padding,
            bias=False,
        )

        if pretrained:
            with torch.no_grad():
                w = old_conv.weight.data
                w_mean = w.mean(dim=1, keepdim=True)
                new_conv.weight.copy_(w_mean.repeat(1, in_ch, 1, 1))

        model.features[0][0] = new_conv

        # ----------------------------
        # Encoder backbone
        # ----------------------------
        self.features = model.features
        self.pool = nn.AdaptiveAvgPool2d(1)

        # MobileNetV2 final channels = 1280
        self.fc = nn.Linear(1280, out_dim)
        self.norm = nn.LayerNorm(out_dim)

    def forward(self, x):
        x = self.features(x)
        x = self.pool(x).flatten(1)
        x = self.fc(x)
        x = self.norm(x)
        return x





# ============================================================
# Fusion Modules
# ============================================================
class GatedFusion(nn.Module):
    def __init__(self, dim: int):
        super().__init__()
        self.gate = nn.Sequential(
            nn.Linear(dim * 2, dim),
            nn.Sigmoid()
        )

    def forward(self, feat_s, feat_f):
        g = self.gate(torch.cat([feat_s, feat_f], dim=1))
        return g * feat_s + (1.0 - g) * feat_f


class CrossAttentionFusion(nn.Module):
    def __init__(self, dim: int):
        super().__init__()
        self.q = nn.Linear(dim, dim)
        self.k = nn.Linear(dim, dim)
        self.v = nn.Linear(dim, dim)
        self.scale = dim ** -0.5

    def forward(self, feat_s, feat_f):
        Q = self.q(feat_s)
        K = self.k(feat_f)
        V = self.v(feat_f)

        attn = torch.softmax(
            (Q * K).sum(dim=1, keepdim=True) * self.scale,
            dim=1
        )

        return feat_s + attn * V

# ============================================================
# Parallel Spatial–Frequency Network
# ============================================================
class ParallelSpatialFrequencyNet(nn.Module):

    def __init__(
        self,
        num_classes: int = 2,
        feat_dim: int = 512,
        proj_dim: int = 128,
        freq_mode: str = "both",
        branch_mode: str = "both",
        fusion_type: str = "concat",
        pretrained: bool = True,
    ):
        super().__init__()

        assert branch_mode in ["spatial", "frequency", "both"]
        assert freq_mode in ["magnitude", "phase", "both"]
        assert fusion_type in ["concat", "avg", "gate", "cross_attn"]

        self.branch_mode = branch_mode
        self.freq_mode = freq_mode
        self.fusion_type = fusion_type

        # ---------------- Spatial encoder ----------------
        if branch_mode in ["spatial", "both"]:
            self.spatial_encoder = MobileNetV2Encoder(
                in_ch=1, out_dim=feat_dim, pretrained=pretrained
            )
            self.spatial_proj = ProjectionHead(feat_dim, proj_dim)
        else:
            self.spatial_encoder = None
            self.spatial_proj = None

        # ---------------- Frequency encoder ----------------
        if branch_mode in ["frequency", "both"]:
            freq_in_ch = 2 if freq_mode == "both" else 1
            self.freq_encoder = MobileNetV2Encoder(
                in_ch=freq_in_ch, out_dim=feat_dim, pretrained=pretrained
            )
            self.freq_proj = ProjectionHead(feat_dim, proj_dim)
        else:
            self.freq_encoder = None
            self.freq_proj = None

        # ---------------- Fusion ----------------
        if branch_mode == "both":

            if fusion_type == "concat":
                fusion_dim = feat_dim * 2
                self.fusion = None

            elif fusion_type == "avg":
                fusion_dim = feat_dim
                self.fusion = "avg"

            elif fusion_type == "gate":
                fusion_dim = feat_dim
                self.fusion = GatedFusion(feat_dim)

            elif fusion_type == "cross_attn":
                fusion_dim = feat_dim
                self.fusion = CrossAttentionFusion(feat_dim)

        else:
            fusion_dim = feat_dim
            self.fusion = None

        # project to keep capacity fair
        self.fusion_proj = nn.Linear(fusion_dim, feat_dim)

        # ---------------- Classifier ----------------
        self.classifier = nn.Sequential(
            nn.Linear(feat_dim, 512),
            nn.LayerNorm(512),
            nn.ReLU(inplace=True),
            nn.Dropout(0.3),
            nn.Linear(512, num_classes),
        )

    # ====================================================
    # Frequency Transform
    # ====================================================
    def compute_frequency_map(self, x: torch.Tensor) -> torch.Tensor:
        fft = torch.fft.fft2(x, dim=(-2, -1))
        fft = torch.fft.fftshift(fft, dim=(-2, -1))

        magnitude = torch.log1p(torch.abs(fft))
        phase = torch.angle(fft)

        mag_mean = magnitude.mean(dim=(2, 3), keepdim=True)
        mag_std = magnitude.std(dim=(2, 3), keepdim=True) + 1e-6
        magnitude = (magnitude - mag_mean) / mag_std

        phase = phase / torch.pi

        if self.freq_mode == "magnitude":
            return magnitude
        elif self.freq_mode == "phase":
            return phase
        else:
            return torch.cat([magnitude, phase], dim=1)

    # ====================================================
    # Forward
    # ====================================================
    def forward(self, x: torch.Tensor):
        feats = []
        proj_s, proj_f = None, None

        if self.branch_mode in ["spatial", "both"]:
            spatial_feat = self.spatial_encoder(x)
            feats.append(spatial_feat)
            proj_s = self.spatial_proj(spatial_feat)

        if self.branch_mode in ["frequency", "both"]:
            freq = self.compute_frequency_map(x)
            freq_feat = self.freq_encoder(freq)
            feats.append(freq_feat)
            proj_f = self.freq_proj(freq_feat)

        if len(feats) == 1:
            fused = feats[0]
        else:
            feat_s, feat_f = feats

            if self.fusion_type == "concat":
                fused = torch.cat([feat_s, feat_f], dim=1)
            elif self.fusion_type == "avg":
                fused = 0.5 * (feat_s + feat_f)
            else:
                fused = self.fusion(feat_s, feat_f)

            fused = self.fusion_proj(fused)

        logits = self.classifier(fused)
        return logits, proj_s, proj_f
