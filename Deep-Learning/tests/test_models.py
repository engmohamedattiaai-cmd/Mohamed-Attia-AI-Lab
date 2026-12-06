
import unittest

import torch

from src.models.custom_cnn import build_custom_cnn
from src.models.resnet18 import build_resnet18
from src.models.mobilenetv2 import build_mobilenetv2
from src.models.dual_branch import build_dual_branch


class TestPotatoModels(unittest.TestCase):

    def setUp(self):
        self.device = torch.device("cpu")
        self.input_tensor = torch.randn(2, 3, 160, 160)

    def check_model_output(self, model):
        model = model.to(self.device)
        model.eval()

        with torch.no_grad():
            output = model(self.input_tensor)

        self.assertEqual(output.shape, (2, 3))
        self.assertTrue(torch.isfinite(output).all())

    def test_custom_cnn(self):
        model = build_custom_cnn(num_classes=3)
        self.check_model_output(model)

    def test_resnet18(self):
        model = build_resnet18(
            num_classes=3,
            pretrained=False
        )
        self.check_model_output(model)

    def test_mobilenetv2(self):
        model = build_mobilenetv2(
            num_classes=3,
            pretrained=False
        )
        self.check_model_output(model)

    def test_dual_branch(self):
        model = build_dual_branch(
            num_classes=3,
            pretrained=False
        )

        # ViT-B/16 requires 224x224 input.
        model.eval()
        input_tensor = torch.randn(1, 3, 224, 224)

        with torch.no_grad():
            output = model(input_tensor)

        self.assertEqual(output.shape, (1, 3))
        self.assertTrue(torch.isfinite(output).all())


if __name__ == "__main__":
    unittest.main(verbosity=2)
