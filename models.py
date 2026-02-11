import torch
import torch.nn as nn
import torch.nn.functional as F
from torchvision import models


class SEBlock(nn.Module):
    """Squeeze-and-Excitation attention module."""
    def __init__(self, channels, reduction=16):
        super().__init__()
        self.avg_pool = nn.AdaptiveAvgPool2d(1)
        self.fc = nn.Sequential(
            nn.Linear(channels, channels // reduction, bias=False),
            nn.ReLU(inplace=True),
            nn.Linear(channels // reduction, channels, bias=False),
            nn.Sigmoid()
        )
    
    def forward(self, x):
        b, c, _, _ = x.size()
        y = self.avg_pool(x).view(b, c)
        y = self.fc(y).view(b, c, 1, 1)
        return x * y.expand_as(x)


class PhaseGuidedAttention(nn.Module):
    """
    Phase-guided attention module: combines phase with SE-like attention for better use of phase features.
    """
    def __init__(self, in_channels, reduction=16):
        super().__init__()
        self.in_channels = in_channels
        
        # Phase feature extraction
        self.phase_conv = nn.Sequential(
            nn.Conv2d(1, in_channels // 4, kernel_size=3, padding=1),
            nn.BatchNorm2d(in_channels // 4),
            nn.ReLU(inplace=True),
            nn.Conv2d(in_channels // 4, in_channels // 2, kernel_size=3, padding=1),
            nn.BatchNorm2d(in_channels // 2),
            nn.ReLU(inplace=True),
            nn.Conv2d(in_channels // 2, in_channels, kernel_size=1)  # Match channel count
        )
        
        # Channel attention (SE-like)
        self.channel_attention = nn.Sequential(
            nn.AdaptiveAvgPool2d(1),
            nn.Conv2d(in_channels * 2, in_channels // reduction, kernel_size=1),
            nn.ReLU(inplace=True),
            nn.Conv2d(in_channels // reduction, in_channels, kernel_size=1),
            nn.Sigmoid()
        )
        
        # Spatial attention
        self.spatial_attention = nn.Sequential(
            nn.Conv2d(in_channels * 2, in_channels // reduction, kernel_size=1),
            nn.ReLU(inplace=True),
            nn.Conv2d(in_channels // reduction, 1, kernel_size=1),
            nn.Sigmoid()
        )
        
        # Feature fusion
        self.fusion = nn.Sequential(
            nn.Conv2d(in_channels * 2, in_channels, kernel_size=1),
            nn.BatchNorm2d(in_channels),
            nn.ReLU(inplace=True)
        )
        
    def forward(self, magnitude_features, phase):
        """
        Args:
            magnitude_features: Magnitude features (B, C, H, W)
            phase: Phase (B, 1, H, W); will be resized to match magnitude_features
        """
        # Extract phase features
        phase_resized = F.interpolate(phase, size=magnitude_features.shape[2:], 
                                     mode='bilinear', align_corners=False)
        phase_features = self.phase_conv(phase_resized)  # (B, C, H, W)
        
        # Concatenate magnitude and phase
        combined = torch.cat([magnitude_features, phase_features], dim=1)  # (B, 2C, H, W)
        
        # Channel attention
        channel_att = self.channel_attention(combined)  # (B, C, 1, 1)
        magnitude_features = magnitude_features * channel_att
        
        # Spatial attention
        spatial_att = self.spatial_attention(combined)  # (B, 1, H, W)
        magnitude_features = magnitude_features * spatial_att
        
        # Feature fusion (residual)
        fused = self.fusion(combined)  # (B, C, H, W)
        enhanced_features = magnitude_features + fused
        
        return enhanced_features


class LightweightPhaseGuide(nn.Module):
    """
    Lightweight phase-guided module for early stages; fewer parameters but effective use of phase.
    """
    def __init__(self, channels):
        super().__init__()
        # Lightweight phase feature extraction
        self.phase_conv = nn.Sequential(
            nn.Conv2d(1, channels // 8, kernel_size=3, padding=1),
            nn.BatchNorm2d(channels // 8),
            nn.ReLU(inplace=True),
            nn.Conv2d(channels // 8, channels // 4, kernel_size=1)
        )
        
        # Phase-guided channel attention
        self.phase_channel_att = nn.Sequential(
            nn.AdaptiveAvgPool2d(1),
            nn.Conv2d(channels // 4, channels // 16, kernel_size=1),
            nn.ReLU(inplace=True),
            nn.Conv2d(channels // 16, channels, kernel_size=1),
            nn.Sigmoid()
        )
    
    def forward(self, magnitude_features, phase):
        phase_resized = F.interpolate(phase, size=magnitude_features.shape[2:], 
                                     mode='bilinear', align_corners=False)
        phase_features = self.phase_conv(phase_resized)  # (B, C//4, H, W)
        phase_att = self.phase_channel_att(phase_features)  # (B, C, 1, 1)
        return magnitude_features * (1 + 0.3 * phase_att)  # Lightweight enhancement


class PhaseFrequencyInteraction(nn.Module):
    """
    Phase-frequency interaction module: uses phase effectively along the frequency dimension.
    """
    def __init__(self, channels):
        super().__init__()
        # Frequency attention (pool over time, keep frequency)
        self.freq_attention = nn.Sequential(
            nn.AdaptiveAvgPool2d((None, 1)),
            nn.Conv2d(channels, channels // 4, kernel_size=1),
            nn.ReLU(inplace=True),
            nn.Conv2d(channels // 4, channels, kernel_size=1),
            nn.Sigmoid()
        )
        
        # Time attention (pool over frequency, keep time)
        self.time_attention = nn.Sequential(
            nn.AdaptiveAvgPool2d((1, None)),
            nn.Conv2d(channels, channels // 4, kernel_size=1),
            nn.ReLU(inplace=True),
            nn.Conv2d(channels // 4, channels, kernel_size=1),
            nn.Sigmoid()
        )
        
        # Phase feature extraction (depthwise separable to reduce params)
        self.phase_conv = nn.Sequential(
            nn.Conv2d(1, channels // 4, kernel_size=3, padding=1, groups=1),
            nn.BatchNorm2d(channels // 4),
            nn.ReLU(inplace=True),
            nn.Conv2d(channels // 4, channels // 4, kernel_size=3, padding=1, groups=channels // 4),  # Depthwise
            nn.BatchNorm2d(channels // 4),
            nn.ReLU(inplace=True),
            nn.Conv2d(channels // 4, channels // 2, kernel_size=1)  # Pointwise
        )
        
        # Phase-magnitude interaction
        self.interaction = nn.Sequential(
            nn.Conv2d(channels + channels // 2, channels, kernel_size=3, padding=1),
            nn.BatchNorm2d(channels),
            nn.ReLU(inplace=True),
            nn.Conv2d(channels, channels, kernel_size=1),
            nn.BatchNorm2d(channels)
        )
        
        # SE attention
        self.se = SEBlock(channels, reduction=8)
        
        # Learnable fusion weight
        self.adaptive_weight = nn.Parameter(torch.ones(1) * 0.5)
    
    def forward(self, magnitude_features, phase):
        """
        Args:
            magnitude_features: Magnitude features (B, C, H, W)
            phase: Phase (B, 1, H, W); will be resized to match magnitude_features
        """
        # Frequency attention
        freq_att = self.freq_attention(magnitude_features)
        magnitude_features = magnitude_features * freq_att
        
        # Time attention
        time_att = self.time_attention(magnitude_features)
        magnitude_features = magnitude_features * time_att
        
        # Phase feature extraction
        phase_resized = F.interpolate(phase, size=magnitude_features.shape[2:], 
                                     mode='bilinear', align_corners=False)
        phase_features = self.phase_conv(phase_resized)  # (B, C//2, H, W)
        
        # Phase-magnitude interaction (residual + adaptive weight)
        combined = torch.cat([magnitude_features, phase_features], dim=1)  # (B, C+C//2, H, W)
        enhanced = self.interaction(combined)  # (B, C, H, W)
        enhanced = magnitude_features + self.adaptive_weight * enhanced
        
        # SE enhancement
        enhanced = self.se(enhanced)
        
        return enhanced


# ==================== Option 1: ConvNeXt + phase guidance ====================

class ConvNeXtBlock(nn.Module):
    """ConvNeXt basic block."""
    def __init__(self, dim, drop_path=0., layer_scale_init_value=1e-6):
        super().__init__()
        self.dwconv = nn.Conv2d(dim, dim, kernel_size=7, padding=3, groups=dim)  # Depthwise
        self.norm = nn.LayerNorm(dim, eps=1e-6)
        self.pwconv1 = nn.Linear(dim, 4 * dim)  # Pointwise 1
        self.act = nn.GELU()
        self.pwconv2 = nn.Linear(4 * dim, dim)  # Pointwise 2
        self.gamma = nn.Parameter(layer_scale_init_value * torch.ones((dim)), 
                                  requires_grad=True) if layer_scale_init_value > 0 else None
        self.drop_path = DropPath(drop_path) if drop_path > 0. else nn.Identity()
    
    def forward(self, x):
        input = x
        x = self.dwconv(x)
        x = x.permute(0, 2, 3, 1)  # (B, H, W, C)
        x = self.norm(x)
        x = self.pwconv1(x)
        x = self.act(x)
        x = self.pwconv2(x)
        if self.gamma is not None:
            x = self.gamma * x
        x = x.permute(0, 3, 1, 2)  # (B, C, H, W)
        x = input + self.drop_path(x)
        return x


class DropPath(nn.Module):
    """Drop paths (Stochastic Depth)"""
    def __init__(self, drop_prob=None):
        super().__init__()
        self.drop_prob = drop_prob

    def forward(self, x):
        if self.drop_prob == 0. or not self.training:
            return x
        keep_prob = 1 - self.drop_prob
        random_tensor = keep_prob + torch.rand(x.shape[0], 1, 1, 1, device=x.device)
        random_tensor.floor_()
        output = x.div(keep_prob) * random_tensor
        return output


class ConvNeXtStage(nn.Module):
    """One ConvNeXt stage."""
    def __init__(self, dim, depth, drop_path=0., layer_scale_init_value=1e-6):
        super().__init__()
        self.blocks = nn.ModuleList([
            ConvNeXtBlock(dim=dim, drop_path=drop_path[i] if isinstance(drop_path, list) else drop_path,
                         layer_scale_init_value=layer_scale_init_value)
            for i in range(depth)
        ])
    
    def forward(self, x):
        for block in self.blocks:
            x = block(x)
        return x


class PhaseGuidedConvNeXt(nn.Module):
    """
    ConvNeXt + phase-guided network.
    
    Architecture:
        Input: Mel spectrogram + phase
          -> Enhanced stem (ResNet50-like early layers)
          -> ConvNeXt Stage 1-2 (base feature extraction)
          -> Phase-frequency interaction
          -> ConvNeXt Stage 3-4 + phase-guided attention
          -> Multi-scale feature fusion
          -> Global average pool -> classification
    """
    def __init__(self, num_classes=4, 
                 depths=[3, 3, 27, 3],  # Deeper, especially stage3
                 dims=[128, 256, 512, 1024],  # More channels, ResNet50-like
                 drop_path_rate=0.1):
        super().__init__()
        
        # Enhanced stem (ResNet50-like)
        self.stem = nn.Sequential(
            nn.Conv2d(1, dims[0] // 2, kernel_size=7, stride=2, padding=3, bias=False),
            nn.BatchNorm2d(dims[0] // 2),
            nn.ReLU(inplace=True),
            nn.Conv2d(dims[0] // 2, dims[0], kernel_size=3, stride=2, padding=1, bias=False),
            nn.BatchNorm2d(dims[0]),
            nn.ReLU(inplace=True)
        )
        
        # Drop path schedule
        dpr = [x.item() for x in torch.linspace(0, drop_path_rate, sum(depths))]
        
        # Stage 1-2: base features + lightweight phase guidance
        self.stage1 = ConvNeXtStage(dims[0], depths[0], drop_path=dpr[0:depths[0]], layer_scale_init_value=1e-6)
        self.se1 = SEBlock(dims[0], reduction=16)
        self.light_phase_guide1 = LightweightPhaseGuide(dims[0])
        self.downsample1_norm = nn.LayerNorm(dims[0], eps=1e-6)
        self.downsample1_conv = nn.Conv2d(dims[0], dims[1], kernel_size=2, stride=2)
        
        self.stage2 = ConvNeXtStage(dims[1], depths[1], drop_path=dpr[sum(depths[0:1]):sum(depths[0:2])], layer_scale_init_value=1e-6)
        self.se2 = SEBlock(dims[1], reduction=16)
        self.light_phase_guide2 = LightweightPhaseGuide(dims[1])
        self.downsample2_norm = nn.LayerNorm(dims[1], eps=1e-6)
        self.downsample2_conv = nn.Conv2d(dims[1], dims[2], kernel_size=2, stride=2)
        
        # Phase-frequency interaction (between stage2 and stage3)
        self.phase_freq_interaction = PhaseFrequencyInteraction(dims[2])
        
        # Stage 3-4: higher-level features + phase guidance
        self.stage3 = ConvNeXtStage(dims[2], depths[2], drop_path=dpr[sum(depths[0:2]):sum(depths[0:3])], layer_scale_init_value=1e-6)
        self.phase_attention3 = PhaseGuidedAttention(dims[2])
        
        self.downsample3_norm = nn.LayerNorm(dims[2], eps=1e-6)
        self.downsample3_conv = nn.Conv2d(dims[2], dims[3], kernel_size=2, stride=2)
        
        self.stage4 = ConvNeXtStage(dims[3], depths[3], drop_path=dpr[sum(depths[0:3]):sum(depths)], layer_scale_init_value=1e-6)
        self.phase_attention4 = PhaseGuidedAttention(dims[3])
        
        # FPN: multi-scale feature fusion (stage2, stage3, stage4)
        self.fpn_conv2 = nn.Conv2d(dims[1], dims[3] // 4, kernel_size=1)
        self.fpn_conv3 = nn.Conv2d(dims[2], dims[3] // 2, kernel_size=1)
        
        self.feature_fusion = nn.Sequential(
            nn.Conv2d(dims[3] + dims[3] // 2 + dims[3] // 4, dims[3], kernel_size=3, padding=1),
            nn.BatchNorm2d(dims[3]),
            nn.ReLU(inplace=True),
            nn.Conv2d(dims[3], dims[3], kernel_size=1),
            nn.BatchNorm2d(dims[3]),
            nn.ReLU(inplace=True)
        )
        
        # Learnable fusion weights for 3 scales
        self.fusion_weights = nn.Parameter(torch.ones(3) / 3)
        
        # Global average pool and classifier
        self.norm = nn.LayerNorm(dims[3], eps=1e-6)
        self.avgpool = nn.AdaptiveAvgPool2d(1)
        self.dropout = nn.Dropout(0.2)
        self.fc = nn.Linear(dims[3], num_classes)
        
        self.apply(self._init_weights)
    
    def _init_weights(self, m):
        if isinstance(m, (nn.Conv2d, nn.Linear)):
            nn.init.trunc_normal_(m.weight, std=0.02)
            if m.bias is not None:
                nn.init.constant_(m.bias, 0)
    
    def forward(self, magnitude_image, phase=None):
        """
        Args:
            magnitude_image: Mel spectrogram (B, 1, 224, 224)
            phase: Phase (B, 1, H, W); resized when needed
        Returns:
            logits: Class scores (B, num_classes)
        """
        x = self.stem(magnitude_image)  # (B, C, H, W)
        
        # Stage 1
        x = self.stage1(x)
        x = self.se1(x)
        if phase is not None:
            x = self.light_phase_guide1(x, phase)
        # Downsample: LayerNorm + Conv
        x = x.permute(0, 2, 3, 1).contiguous()
        x = self.downsample1_norm(x)
        x = x.permute(0, 3, 1, 2).contiguous()
        x = self.downsample1_conv(x)
        
        # Stage 2 (keep for FPN)
        x2 = self.stage2(x)
        x2 = self.se2(x2)
        if phase is not None:
            x2 = self.light_phase_guide2(x2, phase)
        
        x = x2.permute(0, 2, 3, 1).contiguous()
        x = self.downsample2_norm(x)
        x = x.permute(0, 3, 1, 2).contiguous()
        x = self.downsample2_conv(x)
        
        # Phase-frequency interaction (after stage2)
        if phase is not None:
            phase_resized = F.interpolate(phase, size=x.shape[2:], mode='bilinear', align_corners=False)
            x = self.phase_freq_interaction(x, phase_resized)
        
        # Stage 3 (keep for FPN)
        x3 = self.stage3(x)
        if phase is not None:
            phase_resized = F.interpolate(phase, size=x3.shape[2:], mode='bilinear', align_corners=False)
            x3 = self.phase_attention3(x3, phase_resized)
        
        x = x3.permute(0, 2, 3, 1).contiguous()
        x = self.downsample3_norm(x)
        x = x.permute(0, 3, 1, 2).contiguous()
        x = self.downsample3_conv(x)
        
        # Stage 4
        x4 = self.stage4(x)
        if phase is not None:
            phase_resized = F.interpolate(phase, size=x4.shape[2:], mode='bilinear', align_corners=False)
            x4 = self.phase_attention4(x4, phase_resized)
        
        # FPN: upsample stage2/stage3 features to stage4 size and fuse
        fpn_x2 = self.fpn_conv2(x2)
        fpn_x2 = F.interpolate(fpn_x2, size=x4.shape[2:], mode='bilinear', align_corners=False)
        
        fpn_x3 = self.fpn_conv3(x3)
        fpn_x3 = F.interpolate(fpn_x3, size=x4.shape[2:], mode='bilinear', align_corners=False)
        
        # Softmax-normalized fusion weights
        weights = F.softmax(self.fusion_weights, dim=0)
        fused_features = torch.cat([
            weights[0] * fpn_x2,
            weights[1] * fpn_x3,
            weights[2] * x4
        ], dim=1)
        
        x = self.feature_fusion(fused_features)
        
        # Classification
        x = self.norm(x.permute(0, 2, 3, 1).contiguous())
        x = x.permute(0, 3, 1, 2)
        x = self.avgpool(x)
        x = torch.flatten(x, 1)
        x = self.dropout(x)
        logits = self.fc(x)
        
        return logits


def create_phase_guided_convnext_model(num_classes):
    """
    Create ConvNeXt + phase-guided model.
    
    Design: deeper stage3, more channels, enhanced stem (ResNet50-like),
    phase-guided channel+spatial attention, SE blocks, multi-scale fusion, dropout.
    
    Args:
        num_classes: Number of classes
    
    Returns:
        PhaseGuidedConvNeXt model
    """
    model = PhaseGuidedConvNeXt(
        num_classes=num_classes,
        depths=[3, 3, 27, 3],  # Deeper stage3
        dims=[128, 256, 512, 1024],  # ResNet50-like capacity
        drop_path_rate=0.1
    )
    return model


