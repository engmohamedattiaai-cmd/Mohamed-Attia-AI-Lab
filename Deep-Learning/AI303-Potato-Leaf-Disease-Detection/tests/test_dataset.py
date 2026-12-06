
import unittest
from pathlib import Path

import torch

from src.datasets.potato_dataset import (
    build_datasets,
    build_dataloaders,
    CLASS_NAMES
)


class TestPotatoDataset(unittest.TestCase):

    @classmethod
    def setUpClass(cls):
        cls.data_dir = Path("data/raw/original_dataset")

    def test_dataset_directories_exist(self):
        for split in ["Training", "Validation", "Testing"]:
            self.assertTrue(
                (self.data_dir / split).is_dir(),
                f"Missing dataset directory: {split}"
            )

    def test_dataset_classes(self):
        train, val, test = build_datasets(self.data_dir)

        self.assertEqual(train.classes, CLASS_NAMES)
        self.assertEqual(val.classes, CLASS_NAMES)
        self.assertEqual(test.classes, CLASS_NAMES)

    def test_dataset_counts(self):
        train, val, test = build_datasets(self.data_dir)

        self.assertEqual(len(train), 3251)
        self.assertEqual(len(val), 416)
        self.assertEqual(len(test), 405)

    def test_dataloader_batch_shape(self):
        loaders = build_dataloaders(
            data_dir=self.data_dir,
            batch_size=4,
            image_size=160,
            num_workers=0
        )

        images, labels = next(iter(loaders["Training"]))

        self.assertEqual(images.shape, (4, 3, 160, 160))
        self.assertEqual(labels.shape, (4,))
        self.assertTrue(torch.is_tensor(images))
        self.assertTrue(torch.is_tensor(labels))

    def test_labels_are_valid(self):
        train, _, _ = build_datasets(self.data_dir)

        _, label = train[0]

        self.assertGreaterEqual(label, 0)
        self.assertLess(label, len(CLASS_NAMES))


if __name__ == "__main__":
    unittest.main(verbosity=2)
