
import torch.nn as nn
from torchvision import models


class ResNet18(nn.Module):

    def __init__(self, num_classes=3, pretrained=True):
        super().__init__()

        weights = (
            models.ResNet18_Weights.DEFAULT
            if pretrained else None
        )

        self.model = models.resnet18(weights=weights)

        # Replace the original 1000-class output layer
        in_features = self.model.fc.in_features
        self.model.fc = nn.Linear(in_features, num_classes)

    def forward(self, x):
        return self.model(x)


def build_resnet18(num_classes=3, pretrained=True):
    return ResNet18(
        num_classes=num_classes,
        pretrained=pretrained
    )
