import torch
import torch.nn as nn
import torch.nn.functional as F
from torchvision import models


# ----------------------------------------------------------
# Multi-Area Attention (Sigmoid version)
# ----------------------------------------------------------

class MultiAreaAttention(nn.Module):

    def __init__(self, in_channels, num_classes=3):
        super().__init__()
        self.num_classes = num_classes
        self.attention_conv = nn.Conv2d(in_channels, num_classes, 1)

    def forward(self, F_cnn):

        attention_maps = torch.sigmoid(self.attention_conv(F_cnn))

        attended = 0
        for i in range(self.num_classes):
            A = attention_maps[:, i:i+1]
            attended += F_cnn * A

        return attended, attention_maps


# ----------------------------------------------------------
# CNN + ViT Fusion Model
# ----------------------------------------------------------

class CNN_ViT_Fusion(nn.Module):

    def __init__(self, num_classes=3, embed_dim=512, num_heads=8, num_layers=2):
        super().__init__()

        # --------------------------
        # CNN Backbone (ResNet50)
        # --------------------------
        backbone = models.resnet50(weights="IMAGENET1K_V1")
        self.cnn = backbone

        # --------------------------
        # Reduce dimension for ViT
        # --------------------------
        self.channel_reduce = nn.Conv2d(2048, embed_dim, 1)

        # --------------------------
        # Transformer Encoder
        # --------------------------
        encoder_layer = nn.TransformerEncoderLayer(
            d_model=embed_dim,
            nhead=num_heads,
            dim_feedforward=embed_dim * 2,
            batch_first=True
        )

        self.transformer = nn.TransformerEncoder(
            encoder_layer,
            num_layers=num_layers
        )

        # --------------------------
        # Expand back to 2048
        # --------------------------
        self.channel_expand = nn.Conv2d(embed_dim, 2048, 1)

        # --------------------------
        # Fusion layer
        # --------------------------
        self.fusion_conv = nn.Conv2d(4096, 2048, 1)

        # --------------------------
        # Attention + Classifier
        # --------------------------
        self.attention = MultiAreaAttention(2048, num_classes)
        self.pool = nn.AdaptiveAvgPool2d(1)
        self.classifier = nn.Linear(2048, num_classes)

    def forward(self, x, return_attention=False, return_features=False):

        input_size = x.shape[-2:]

        # --------------------------
        # CNN Forward
        # --------------------------
        x = self.cnn.conv1(x)
        x = self.cnn.bn1(x)
        x = self.cnn.relu(x)
        x = self.cnn.maxpool(x)

        x = self.cnn.layer1(x)
        x = self.cnn.layer2(x)
        x = self.cnn.layer3(x)
        x = self.cnn.layer4(x)

        F_cnn = x  # B x 2048 x H x W
        B, C, H, W = F_cnn.shape

        # --------------------------
        # Prepare for Transformer
        # --------------------------
        F_reduced = self.channel_reduce(F_cnn)  # B x embed_dim x H x W
        F_flat = F_reduced.flatten(2).transpose(1, 2)  # B x (HW) x embed_dim

        # --------------------------
        # Transformer
        # --------------------------
        F_vit = self.transformer(F_flat)

        # Restore spatial form
        F_vit = F_vit.transpose(1, 2).reshape(B, -1, H, W)

        # Expand channels back
        F_vit = self.channel_expand(F_vit)

        # --------------------------
        # Fusion (Concatenation)
        # --------------------------
        F_fused = torch.cat([F_cnn, F_vit], dim=1)
        F_fused = self.fusion_conv(F_fused)

        # --------------------------
        # Attention + Classification
        # --------------------------
        F_area, attention_maps = self.attention(F_fused)
        pooled = self.pool(F_area).flatten(1)
        logits = self.classifier(pooled)
        if return_features:
         return logits, pooled

        if return_attention:

            attention_maps_up = F.interpolate(
                attention_maps,
                size=input_size,
                mode="bilinear",
                align_corners=False
            )

            preds = torch.argmax(logits, dim=1)

            selected_maps = []
            for i in range(len(preds)):
                selected_maps.append(
                    attention_maps_up[i, preds[i]].unsqueeze(0)
                )

            selected_maps = torch.stack(selected_maps)

            return logits, selected_maps, attention_maps_up

        return logits