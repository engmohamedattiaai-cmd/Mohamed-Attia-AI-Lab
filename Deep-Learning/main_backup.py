
from pathlib import Path
import argparse
import sys

PROJECT_ROOT = Path(__file__).resolve().parent

if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))


def show_project_info():
    print("=" * 55)
    print("AI303 - POTATO LEAF DISEASE DETECTION")
    print("=" * 55)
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

    print("\nAvailable models:")
    print("- custom_cnn")
    print("- resnet18")
    print("- mobilenetv2")
    print("- dual_branch")


def run_training():
    print("\nStarting Custom CNN training...")
    from train import main
    main()


def run_evaluation(model_name):
    evaluation_scripts = {
        "custom_cnn": "evaluate.py",
        "resnet18": "evaluate_resnet18.py",
        "mobilenetv2": "evaluate_mobilenetv2.py",
        "dual_branch": "evaluate_dual_branch.py",
    }

    script = evaluation_scripts[model_name]
    script_path = PROJECT_ROOT / script

    if not script_path.exists():
        raise FileNotFoundError(
            f"Evaluation script not found: {script_path}"
        )

    print(f"\nRunning evaluation for {model_name}...")

    import subprocess

    subprocess.run(
        [sys.executable, str(script_path)],
        cwd=PROJECT_ROOT,
        check=True
    )


def run_prediction(image_path):
    from predict import load_model, predict

    print("\nLoading MobileNetV2 model...")
    model = load_model()

    predicted_class, confidence, probabilities = predict(
        image_path,
        model
    )

    print("\nPrediction result:")
    print(f"Class: {predicted_class}")
    print(f"Confidence: {confidence:.2f}%")

    print("\nClass probabilities:")
    from predict import CLASS_NAMES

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
        help="Action to perform"
    )

    parser.add_argument(
        "--model",
        choices=[
            "custom_cnn",
            "resnet18",
            "mobilenetv2",
            "dual_branch"
        ],
        default="mobilenetv2"
    )

    parser.add_argument(
        "--image",
        type=str,
        help="Image path for prediction"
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
            parser.error(
                "Prediction requires --image PATH"
            )
        run_prediction(args.image)


if __name__ == "__main__":
    main()
