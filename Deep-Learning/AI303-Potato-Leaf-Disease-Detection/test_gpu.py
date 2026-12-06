import torch

print("=" * 45)
print("PYTORCH INSTALLATION TEST")
print("=" * 45)

print("PyTorch version:", torch.__version__)
print("Torchvision CUDA build:", torch.version.cuda)
print("CUDA available:", torch.cuda.is_available())

if torch.cuda.is_available():
    print("GPU:", torch.cuda.get_device_name(0))
    print("GPU memory:", round(torch.cuda.get_device_properties(0).total_memory / 1024**3, 2), "GB")

    x = torch.randn(1000, 1000, device="cuda")
    y = torch.randn(1000, 1000, device="cuda")
    z = x @ y

    torch.cuda.synchronize()
    print("GPU calculation:", z.shape)
    print("GPU TEST PASSED!")
else:
    print("GPU is not available.")
    print("We need to inspect CUDA compatibility.")

print("=" * 45)
