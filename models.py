# models.py
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.autograd import Function


# ============ GRL ============ #

class GradReverse(Function):
    @staticmethod
    def forward(ctx, x, lambd):
        ctx.lambd = lambd
        return x.view_as(x)

    @staticmethod
    def backward(ctx, grad_output):
        return grad_output.neg() * ctx.lambd, None


def grad_reverse(x, lambd=1.0):
    return GradReverse.apply(x, lambd)


# ============ 1D-FCN 编码器（无 SE） ============ #

class TemporalEncoderFCN(nn.Module):
    """
    简单 1D-FCN 编码器：
      Conv1d(in->128) -> Conv1d(128->256) -> Conv1d(256->128) -> GAP -> FC -> emb
    """
    def __init__(self, in_channels: int, emb_dim: int = 256):
        super().__init__()
        self.conv1 = nn.Conv1d(in_channels, 128, kernel_size=8, padding=4)
        self.bn1 = nn.BatchNorm1d(128)

        self.conv2 = nn.Conv1d(128, 256, kernel_size=5, padding=2)
        self.bn2 = nn.BatchNorm1d(256)

        self.conv3 = nn.Conv1d(256, 128, kernel_size=3, padding=1)
        self.bn3 = nn.BatchNorm1d(128)

        self.global_pool = nn.AdaptiveAvgPool1d(1)
        self.fc_emb = nn.Linear(128, emb_dim)

    def forward(self, x):
        # x: (B, C, T)
        x = F.relu(self.bn1(self.conv1(x)))
        x = F.relu(self.bn2(self.conv2(x)))
        x = F.relu(self.bn3(self.conv3(x)))
        x = self.global_pool(x).squeeze(-1)  # (B, 128)
        emb = self.fc_emb(x)                 # (B, D)
        emb = F.normalize(emb, dim=1)
        return emb


# ============ 身份识别 + GRL ============ #

class IdentityBiasNet(nn.Module):
    """
    结构：
      - encoder: TemporalEncoderFCN
      - id_classifier: 身份分类头
      - bias_classifier: phase 偏置分类头（通过 GRL 与 encoder 对抗）
    """
    def __init__(self,
                 in_channels: int,
                 num_subjects: int,
                 num_bias_classes: int,
                 emb_dim: int = 256,
                 use_grl: bool = True):
        super().__init__()
        self.use_grl = use_grl
        self.encoder = TemporalEncoderFCN(in_channels, emb_dim=emb_dim)
        self.id_classifier = nn.Linear(emb_dim, num_subjects)
        self.bias_classifier = nn.Linear(emb_dim, num_bias_classes)

    def forward(self, x, grl_lambda: float = 1.0):
        emb = self.encoder(x)             # (B, D)
        logits_id = self.id_classifier(emb)

        if self.use_grl:
            emb_rev = grad_reverse(emb, grl_lambda)
            logits_bias = self.bias_classifier(emb_rev)
        else:
            # 不使用 GRL 时，不回传 bias 梯度
            logits_bias = self.bias_classifier(emb.detach())

        return logits_id, logits_bias, emb


# ============ Siamese 验证头 ============ #

class SiameseVerificationHead(nn.Module):
    """
    输入两段 embedding，输出“同一飞行员”的 logit
    """
    def __init__(self, emb_dim: int = 256):
        super().__init__()
        self.fc = nn.Sequential(
            nn.Linear(emb_dim, 128),
            nn.ReLU(inplace=True),
            nn.Linear(128, 1)
        )

    def forward(self, emb1, emb2):
        dist = torch.abs(emb1 - emb2)
        logit = self.fc(dist).squeeze(-1)
        return logit
