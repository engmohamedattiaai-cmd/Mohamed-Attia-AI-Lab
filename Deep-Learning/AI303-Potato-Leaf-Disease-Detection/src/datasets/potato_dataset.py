
from pathlib import Path

import torch
from torch.utils.data import DataLoader
from torchvision import datasets, transforms


# Project configuration
DATA_DIR = Path("data/raw/original_dataset")

CLASS_NAMES = [
    "Early_Blight",
    "Healthy",
    "Late_Blight",
]

IMAGE_SIZE = 224
BATCH_SIZE = 8

IMAGENET_MEAN = (0.485, 0.456, 0.406)
IMAGENET_STD = (0.229, 0.224, 0.225)


def get_transforms(image_size=IMAGE_SIZE):

    train_transform = transforms.Compose([
        transforms.Resize((image_size, image_size)),
        transforms.RandomHorizontalFlip(p=0.5),
        transforms.RandomRotation(15),
        transforms.ColorJitter(
            brightness=0.15,
            contrast=0.15,
            saturation=0.10
        ),
        transforms.ToTensor(),
        transforms.Normalize(
            IMAGENET_MEAN,
            IMAGENET_STD
        ),
    ])

    eval_transform = transforms.Compose([
        transforms.Resize((image_size, image_size)),
        transforms.ToTensor(),
        transforms.Normalize(
            IMAGENET_MEAN,
            IMAGENET_STD
        ),
    ])

    return train_transform, eval_transform


def build_datasets(data_dir=DATA_DIR, image_size=IMAGE_SIZE):

    data_dir = Path(data_dir)

    train_transform, eval_transform = get_transforms(image_size)

    train_dataset = datasets.ImageFolder(
        data_dir / "Training",
        transform=train_transform
    )

    val_dataset = datasets.ImageFolder(
        data_dir / "Validation",
        transform=eval_transform
    )

    test_dataset = datasets.ImageFolder(
        data_dir / "Testing",
        transform=eval_transform
    )

    expected_mapping = train_dataset.class_to_idx

    if train_dataset.classes != CLASS_NAMES:
        raise ValueError(
            f"Unexpected classes: {train_dataset.classes}"
        )

    for name, dataset in [
        ("Validation", val_dataset),
        ("Testing", test_dataset)
    ]:
        if dataset.class_to_idx != expected_mapping:
            raise ValueError(
                f"Class mapping mismatch in {name}"
            )

    return train_dataset, val_dataset, test_dataset


def build_dataloaders(
    data_dir=DATA_DIR,
    batch_size=BATCH_SIZE,
    image_size=IMAGE_SIZE,
    num_workers=0
):

    train_dataset, val_dataset, test_dataset = build_datasets(
        data_dir,
        image_size
    )

    loaders = {
        "Training": DataLoader(
            train_dataset,
            batch_size=batch_size,
            shuffle=True,
            num_workers=num_workers,
            pin_memory=torch.cuda.is_available()
        ),

        "Validation": DataLoader(
            val_dataset,
            batch_size=batch_size,
            shuffle=False,
            num_workers=num_workers,
            pin_memory=torch.cuda.is_available()
        ),

        "Testing": DataLoader(
            test_dataset,
            batch_size=batch_size,
            shuffle=False,
            num_workers=num_workers,
            pin_memory=torch.cuda.is_available()
        )
    }

    return loaders
