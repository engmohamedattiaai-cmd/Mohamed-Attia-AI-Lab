import torch
from src.datasets.potato_dataset import build_dataloaders

print("Loading dataset...")

loaders = build_dataloaders(
    batch_size=8,
    image_size=224,
    num_workers=0
)

print("\nDataset Summary:")
for name, loader in loaders.items():
    print(f"{name}: {len(loader.dataset)} images")

images, labels = next(iter(loaders["Training"]))

print("\nBatch Test:")
print("Images shape:", images.shape)
print("Labels shape:", labels.shape)
print("Labels:", labels.tolist())

print("\nCUDA available:", torch.cuda.is_available())

if torch.cuda.is_available():
    print("GPU:", torch.cuda.get_device_name(0))

print("\nTEST PASSED!")
