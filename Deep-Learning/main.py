from pathlib import Path
import argparse
import subprocess
import sys

PROJECT_ROOT = Path(__file__).resolve().parent

if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))


MODELS = {
    "custom_cnn": {
        "script": "evaluate.py",
        "checkpoint": "outputs/checkpoints/custom_cnn_best.pth",
    },
    "resnet18": {
        "script": "evaluate_resnet18.py",
        "checkpoint": "outputs/checkpoints/resnet18_best.pth",
    },
    "mobilenetv2": {
        "script": "evaluate_mobilenetv2.py",
        "checkpoint": "outputs/checkpoints/mobilenetv2_best.pth",
    },
    "dual_branch": {
        "script": "evaluate_dual_branch.py",
        "checkpoint": "outputs/checkpoints/dual_branch_best.pth",
    },
}


def show_project_info():
    print("=" * 60)
    print("AI303 - POTATO LEAF DISEASE DETECTION")
    print("=" * 60)
    print(f"Project root: {PROJECT_ROOT}")

    folders = [
        "data/raw/original_dataset",
        "src/models",
        "src/training",
        "src/evaluation",
        "outputs/checkpoints",
        "outputs/results",
    ]

    print("\nProject directories:")
    for folder in folders:
        path = PROJECT_ROOT / folder
        status = "Available" if path.exists() else "Missing"
        print(f"{folder}: {status}")

    print("\nModel checkpoints:")
    for name, info in MODELS.items():
        path = PROJECT_ROOT / info["checkpoint"]
        status = "Available" if path.is_file() else "Missing"
        print(f"{name}: {status}")

    print("\nAvailable models:")
    for name in MODELS:
        print(f"- {name}")


def run_training():
    print("\nTraining through main.py is currently disabled.")
    print("This protects the existing trained checkpoints.")
    print("Use the dedicated model trainer only after reviewing")
    print("its configuration and output checkpoint path.")
    raise SystemExit(2)


def run_evaluation(model_name):
    info = MODELS[model_name]
    script_path = PROJECT_ROOT / info["script"]
    checkpoint_path = PROJECT_ROOT / info["checkpoint"]

    if not script_path.is_file():
        raise FileNotFoundError(
            f"Evaluation script not found: {script_path}"
        )

    if not checkpoint_path.is_file():
        raise FileNotFoundError(
            f"Model checkpoint not found: {checkpoint_path}"
        )

    print(f"\nRunning evaluation for {model_name}...")

    subprocess.run(
        [sys.executable, str(script_path)],
        cwd=PROJECT_ROOT,
        check=True,
    )


def run_prediction(image_path):
    image_path = Path(image_path)

    if not image_path.is_absolute():
        image_path = PROJECT_ROOT / image_path

    if not image_path.is_file():
        raise FileNotFoundError(
            f"Image not found: {image_path}"
        )

    from predict import load_model, predict, CLASS_NAMES

    print("\nLoading MobileNetV2 model...")
    model = load_model()

    predicted_class, confidence, probabilities = predict(
        str(image_path),
        model,
    )

    print("\nPrediction result:")
    print(f"Class: {predicted_class}")
    print(f"Confidence: {confidence:.2f}%")

    print("\nClass probabilities:")
    for index, class_name in enumerate(CLASS_NAMES):
        print(
            f"{class_name}: "
            f"{probabilities[index].item() * 100:.2f}%"
        )


def main():
    parser = argparse.ArgumentParser(
        description="AI303 Potato Disease Project Manager"
    )

    parser.add_argument(
        "action",
        choices=["info", "train", "evaluate", "predict"],
        help="Action to perform",
    )

    parser.add_argument(
        "--model",
        choices=list(MODELS.keys()),
        default="mobilenetv2",
        help="Model used for evaluation",
    )

    parser.add_argument(
        "--image",
        type=str,
        help="Image path for prediction",
    )

    args = parser.parse_args()

    if args.action == "info":
        show_project_info()
    elif args.action == "train":
        run_training()
    elif args.action == "evaluate":
        run_evaluation(args.model)
    elif args.action == "predict":
        if not args.image:
            parser.error("Prediction requires --image PATH")
        run_prediction(args.image)


if __name__ == "__main__":
    main()
