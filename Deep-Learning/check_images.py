from pathlib import Path
from PIL import Image

root = Path("data/raw/original_dataset")
extensions = {".jpg", ".jpeg", ".png"}

total = 0
bad = []

for path in root.rglob("*"):
    if path.is_file() and path.suffix.lower() in extensions:
        total += 1
        try:
            with Image.open(path) as img:
                img.verify()
        except Exception as e:
            bad.append((str(path), str(e)))

print(f"Total images checked: {total}")
print(f"Corrupted images: {len(bad)}")

for path, error in bad:
    print(f"BAD: {path} | {error}")
