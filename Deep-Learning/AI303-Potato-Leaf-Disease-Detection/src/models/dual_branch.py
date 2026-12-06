
import torch
import torch.nn as nn
from torchvision import models


class DualBranchModel(nn.Module):
    def __init__(self, num_classes=3, pretrained=True):
        super().__init__()

        # CNN branch: extracts local image features
        weights = models.ResNet18_Weights.DEFAULT if pretrained else None
        self.cnn_branch = models.resnet18(weights=weights)
        self.cnn_branch.fc = nn.Identity()

        # Vision Transformer branch: extracts global image features
        vit_weights = (
            models.ViT_B_16_Weights.DEFAULT if pretrained else None
        )
        self.vit_branch = models.vit_b_16(weights=vit_weights)
        self.vit_branch.heads = nn.Identity()

        # Feature fusion and classification
        self.classifier = nn.Sequential(
            nn.Linear(512 + 768, 256),
            nn.ReLU(inplace=True),
            nn.Dropout(0.4),
            nn.Linear(256, num_classes)
        )

    def forward(self, x):
        cnn_features = self.cnn_branch(x)
        vit_features = self.vit_branch(x)

        combined_features = torch.cat(
            (cnn_features, vit_features), dim=1
        )

        return self.classifier(combined_features)


def build_dual_branch(num_classes=3, pretrained=True):
    return DualBranchModel(
        num_classes=num_classes,
        pretrained=pretrained
    )
