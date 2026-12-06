
import torch


def get_device(device="auto"):
    """
    Select the computing device.

    Options:
        auto: Use CUDA if available, otherwise CPU.
        cuda: Use NVIDIA GPU (if available).
        cpu: Use CPU.
    """

    device = str(device).lower()

    if device == "auto":
        return torch.device(
            "cuda" if torch.cuda.is_available() else "cpu"
        )

    if device == "cuda":
        if not torch.cuda.is_available():
            raise RuntimeError(
                "CUDA was requested but is not available."
            )
        return torch.device("cuda")

    if device == "cpu":
        return torch.device("cpu")

    raise ValueError(
        "Invalid device. Choose 'auto', 'cuda', or 'cpu'."
    )


def print_device_info(device=None):
    """Print information about the selected device."""

    if device is None:
        device = get_device()

    print(f"Selected device: {device}")

    if device.type == "cuda":
        print(f"GPU name: {torch.cuda.get_device_name(0)}")
        print(
            f"CUDA version: {torch.version.cuda}"
        )
    else:
        print("Running on CPU.")

    return device
