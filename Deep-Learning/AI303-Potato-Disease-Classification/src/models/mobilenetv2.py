
import torch.nn as nn
from torchvision import models


class MobileNetV2(nn.Module):
    def __init__(self, num_classes=3, pretrained=True):
        super().__init__()

        weights = models.MobileNet_V2_Weights.DEFAULT if pretrained else None
        self.model = models.mobilenet_v2(weights=weights)

        in_features = self.model.classifier[1].in_features
        self.model.classifier[1] = nn.Linear(in_features, num_classes)

    def forward(self, x):
        return self.model(x)


def build_mobilenetv2(num_classes=3, pretrained=True):
    return MobileNetV2(
        num_classes=num_classes,
        pretrained=pretrained
    )


#Input Image


#Depthwise Convolution


#Pointwise Convolution (1×1)


#Output Feature Maps