# feature_extractor.py

import torch
import torch.nn as nn
import timm

class FeatureExtractor(nn.Module):
    def __init__(self, model_name='tf_efficientnetv2_s', pretrained=True, output_dim=1280):
        super().__init__()
        self.backbone = timm.create_model(model_name, pretrained=pretrained, features_only=True)
        self.pool = nn.AdaptiveAvgPool2d((1, 1))  # 保底防止某些输出不是全局池化
        self.output_dim = output_dim

    def forward(self, x):
        features = self.backbone(x)[-1]  # 取最后一层特征
        pooled = self.pool(features)
        return pooled.view(pooled.size(0), -1)  # 输出为 (B, output_dim)
