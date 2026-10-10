from pathlib import Path
import shutil

SOURCE_DIR = Path("data/raw/archive (1)/NEU-DET/train/images")
OUTPUT_DIR = Path("data/organized")

CLASSES = [
    "crazing",
    "inclusion",
    "patches",
    "pitted_surface",
    "rolled-in_scale",
    "scratches",
]

OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

total = 0

for class_name in CLASSES:
    source_class_dir = SOURCE_DIR / class_name
    output_class_dir = OUTPUT_DIR / class_name

    output_class_dir.mkdir(parents=True, exist_ok=True)

    images = list(source_class_dir.glob("*.jpg"))

    for image_path in images:
        shutil.copy2(
            image_path,
            output_class_dir / image_path.name
        )

    print(f"{class_name}: {len(images)} images")
    total += len(images)

print(f"\nTotal images copied: {total}")
print("Dataset organization complete.")