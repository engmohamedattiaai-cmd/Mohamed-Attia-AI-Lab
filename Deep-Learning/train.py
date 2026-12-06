
from pathlib import Path
import sys
import torch

PROJECT_ROOT = Path(__file__).resolve().parent

if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.utils.seed import set_seed
from src.datasets.potato_dataset import build_dataloaders
from src.models.custom_cnn import build_custom_cnn


def main():
    print("=" * 55)
    print("POTATO DISEASE - CUSTOM CNN TRAINING")
    print("=" * 55)

    set_seed(42)

    device = torch.device(
        "cuda" if torch.cuda.is_available() else "cpu"
    )
    print(f"Device: {device}")

    loaders = build_dataloaders(
        batch_size=4,
        image_size=160,
        num_workers=0
    )

    print(f"Training images: {len(loaders['Training'].dataset)}")
    print(f"Validation images: {len(loaders['Validation'].dataset)}")

    model = build_custom_cnn(num_classes=3).to(device)

    criterion = torch.nn.CrossEntropyLoss()
    optimizer = torch.optim.Adam(
        model.parameters(),
        lr=0.0001
    )

    checkpoint_dir = PROJECT_ROOT / "outputs" / "checkpoints"
    checkpoint_dir.mkdir(parents=True, exist_ok=True)

    best_accuracy = 0.0
    epochs = 20

    for epoch in range(epochs):
        model.train()

        running_loss = 0.0
        correct = 0
        total = 0

        for images, labels in loaders["Training"]:
            images = images.to(device)
            labels = labels.to(device)

            optimizer.zero_grad()

            outputs = model(images)
            loss = criterion(outputs, labels)

            loss.backward()
            optimizer.step()

            running_loss += loss.item() * images.size(0)
            predictions = outputs.argmax(dim=1)

            total += labels.size(0)
            correct += (predictions == labels).sum().item()

        train_loss = running_loss / total
        train_accuracy = 100.0 * correct / total

        model.eval()

        val_loss_total = 0.0
        val_correct = 0
        val_total = 0

        with torch.no_grad():
            for images, labels in loaders["Validation"]:
                images = images.to(device)
                labels = labels.to(device)

                outputs = model(images)
                loss = criterion(outputs, labels)

                val_loss_total += loss.item() * images.size(0)

                predictions = outputs.argmax(dim=1)
                val_total += labels.size(0)
                val_correct += (predictions == labels).sum().item()

        val_loss = val_loss_total / val_total
        val_accuracy = 100.0 * val_correct / val_total

        print(
            f"Epoch [{epoch + 1}/{epochs}] "
            f"Train Loss: {train_loss:.4f} "
            f"Train Acc: {train_accuracy:.2f}% "
            f"Val Loss: {val_loss:.4f} "
            f"Val Acc: {val_accuracy:.2f}%"
        )

        if val_accuracy > best_accuracy:
            best_accuracy = val_accuracy

            torch.save(
                model.state_dict(),
                checkpoint_dir / "custom_cnn_train_entry_best.pth"
            )

    print("\nTraining completed.")
    print(f"Best validation accuracy: {best_accuracy:.2f}%")


if __name__ == "__main__":
    main()
