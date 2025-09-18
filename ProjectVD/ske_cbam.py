import torch
import torch.nn as nn
import torch.nn.functional as F

class ChannelAttention(nn.Module):
    def __init__(self, in_planes, reduction=16):
        super(ChannelAttention, self).__init__()
        self.avg_pool = nn.AdaptiveAvgPool2d(1)
        self.max_pool = nn.AdaptiveMaxPool2d(1)

        self.fc = nn.Sequential(
            nn.Conv2d(in_planes, in_planes // reduction, 1, bias=False),
            nn.ReLU(),
            nn.Conv2d(in_planes // reduction, in_planes, 1, bias=False)
        )
        self.sigmoid = nn.Sigmoid()

    def forward(self, x):
        avg = self.fc(self.avg_pool(x))
        max = self.fc(self.max_pool(x))
        out = avg + max
        return self.sigmoid(out)


class SpatialAttention(nn.Module):
    def __init__(self, kernel_size=7):
        super(SpatialAttention, self).__init__()
        padding = (kernel_size - 1) // 2
        self.conv = nn.Conv2d(2, 1, kernel_size, padding=padding, bias=False)
        self.sigmoid = nn.Sigmoid()

    def forward(self, x):
        avg = torch.mean(x, dim=1, keepdim=True)
        max, _ = torch.max(x, dim=1, keepdim=True)
        concat = torch.cat([avg, max], dim=1)
        out = self.conv(concat)
        return self.sigmoid(out)


class CBAM(nn.Module):
    def __init__(self, in_channels, reduction=8, kernel_size=7):
        super().__init__()
        # 通道注意力
        self.channel_attention = nn.Sequential(
            nn.AdaptiveAvgPool3d(1),
            nn.Conv3d(in_channels, in_channels // reduction, 1),
            nn.GELU(),
            nn.Conv3d(in_channels // reduction, in_channels, 1),
            nn.Sigmoid()
        )

        # 空间注意力
        self.spatial_attention = nn.Sequential(
            nn.Conv3d(2, 1, (1, kernel_size, kernel_size),
                      padding=(0, kernel_size // 2, kernel_size // 2)),
            nn.BatchNorm3d(1),  # 改用BatchNorm
            nn.Sigmoid()
        )

    def forward(self, x):
        # 输入形状: [N, C, T, V]
        N, C, T, V = x.size()

        # 通道注意力
        ca = self.channel_attention(x.unsqueeze(-1))  # [N, C, 1, 1, 1]
        ca = ca.view(N, C, 1, 1)
        x = x * ca

        # 空间注意力
        sa_in = torch.cat([
            x.mean(dim=1, keepdim=True),  # [N, 1, T, V]
            x.max(dim=1, keepdim=True)[0]
        ], dim=1)  # [N, 2, T, V]
        sa = self.spatial_attention(sa_in.unsqueeze(-1))  # [N, 1, T, V, 1]
        sa = sa.squeeze(-1)

        return x * sa
