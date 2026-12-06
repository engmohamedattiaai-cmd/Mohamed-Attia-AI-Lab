
from pathlib import Path
import argparse
import torch
from PIL import Image
from torchvision import transforms

from src.models.mobilenetv2 import build_mobilenetv2


PROJECT_ROOT = Path(__file__).resolve().parent
CHECKPOINT_PATH = PROJECT_ROOT / "outputs" / "checkpoints" / "mobilenetv2_best.pth"

CLASS_NAMES = ["Early_Blight", "Healthy", "Late_Blight"]

IMAGE_SIZE = 160
IMAGENET_MEAN = (0.485, 0.456, 0.406)
IMAGENET_STD = (0.229, 0.224, 0.225)

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")


def load_model():
    if not CHECKPOINT_PATH.exists():
        raise FileNotFoundError(
            f"Model checkpoint not found: {CHECKPOINT_PATH}"
        )

    model = build_mobilenetv2(
        num_classes=len(CLASS_NAMES),
        pretrained=False
    )

    checkpoint = torch.load(
        CHECKPOINT_PATH,
        map_location=DEVICE,
        weights_only=True
    )

    # Support either a raw state_dict or a checkpoint dictionary.
    if isinstance(checkpoint, dict) and "model_state_dict" in checkpoint:
        state_dict = checkpoint["model_state_dict"]
    else:
        state_dict = checkpoint

    model.load_state_dict(state_dict)
    model.to(DEVICE)
    model.eval()

    return model


def preprocess_image(image_path):
    image_path = Path(image_path)

    if not image_path.exists():
        raise FileNotFoundError(f"Image not found: {image_path}")

    transform = transforms.Compose([
        transforms.Resize((IMAGE_SIZE, IMAGE_SIZE)),
        transforms.ToTensor(),
        transforms.Normalize(IMAGENET_MEAN, IMAGENET_STD)
    ])

    image = Image.open(image_path).convert("RGB")
    image_tensor = transform(image).unsqueeze(0)

    return image_tensor.to(DEVICE)


def predict(image_path, model):
    image_tensor = preprocess_image(image_path)

    with torch.no_grad():
        outputs = model(image_tensor)
        probabilities = torch.softmax(outputs, dim=1)

        confidence, predicted_index = torch.max(
            probabilities, dim=1
        )

    predicted_class = CLASS_NAMES[predicted_index.item()]
    confidence_percentage = confidence.item() * 100

    return predicted_class, confidence_percentage, probabilities[0]


def main():
    parser = argparse.ArgumentParser(
        description="Potato Leaf Disease Prediction"
    )
    parser.add_argument(
        "image",
        type=str,
        help="Path to the potato leaf image"
    )

    args = parser.parse_args()

    print("=" * 50)
    print("POTATO LEAF DISEASE PREDICTION")
    print("=" * 50)
    print(f"Device: {DEVICE}")

    model = load_model()

    predicted_class, confidence, probabilities = predict(
        args.image, model
    )

    print(f"\nPredicted class: {predicted_class}")
    print(f"Confidence: {confidence:.2f}%")

    print("\nClass probabilities:")
    for index, class_name in enumerate(CLASS_NAMES):
        probability = probabilities[index].item() * 100
        print(f"{class_name}: {probability:.2f}%")

    print("\nPrediction completed.")


if __name__ == "__main__":
    main()
