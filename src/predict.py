from pathlib import Path
import argparse

import torch
from torch import nn
from torchvision import models, transforms
from PIL import Image

CHECKPOINT_PATH = Path("outputs/finetune/best_resnet18.pth")

def load_model():
    checkpoint = torch.load(
        CHECKPOINT_PATH,
        map_location="cpu",
        weights_only=True,
    )

    classes = checkpoint["classes"]
    image_size = checkpoint["image_size"]

    weights = models.ResNet18_Weights.DEFAULT
    mean = weights.transforms().mean
    std = weights.transforms().std

    preprocess = transforms.Compose([
        transforms.Resize((image_size, image_size)),
        transforms.ToTensor(),
        transforms.Normalize(mean, std),
    ])

    model = models.resnet18(weights=None)
    model.fc = nn.Linear(model.fc.in_features, len(classes))
    model.load_state_dict(checkpoint["model_state_dict"])
    model.eval()

    return model, classes, preprocess

def predict(image_path):
    model, classes, preprocess = load_model()

    image_path = Path(image_path)
    if not image_path.is_file():
        raise FileNotFoundError(f"Image not found: {image_path}")

    with Image.open(image_path) as image:
        image = image.convert("RGB")
        tensor = preprocess(image).unsqueeze(0)

    with torch.inference_mode():
        logits = model(tensor)
        probabilities = torch.softmax(logits, dim=1)[0]

    confidence, index = torch.max(probabilities, dim=0)

    print(f"Image: {image_path}")
    print(f"Predicted defect: {classes[index.item()]}")
    print(f"Model confidence: {confidence.item() * 100:.2f}%")
    print("\nClass probabilities:")

    for class_index in torch.argsort(probabilities, descending=True):
        name = classes[class_index.item()]
        probability = probabilities[class_index].item() * 100
        print(f"  {name}: {probability:.2f}%")

if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description="Predict a defect class using the trained IndustrialVision model."
    )
    parser.add_argument("image", help="Path to an input defect image")
    args = parser.parse_args()
    predict(args.image)
