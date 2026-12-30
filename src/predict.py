import argparse
import sys
from pathlib import Path

import torch
from PIL import Image
from torchvision import transforms

ROOT_DIR = Path(__file__).resolve().parent.parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from src.model import Net


def load_model(checkpoint_path: Path, device: torch.device):
    ckpt = torch.load(checkpoint_path, map_location=device, weights_only=True)
    classes = ckpt["classes"]

    model = Net(num_classes=len(classes)).to(device)
    model.load_state_dict(ckpt["model_state_dict"])
    model.eval()

    eval_transform = transforms.Compose([
        transforms.Resize(ckpt["img_size"]),
        transforms.CenterCrop(ckpt["img_size"]),
        transforms.ToTensor(),
        transforms.Normalize(ckpt["mean"], ckpt["std"]),
    ])
    return model, classes, eval_transform


def predict_image(
    image_path: Path,
    model: Net,
    classes: list[str],
    eval_transform: transforms.Compose,
    device: torch.device,
):
    with Image.open(image_path) as img:
        tensor = eval_transform(img.convert("RGB")).unsqueeze(0).to(device)

    with torch.no_grad():
        probs = torch.softmax(model(tensor), dim=1)[0].cpu().tolist()

    best_idx = max(range(len(probs)), key=probs.__getitem__)
    return classes[best_idx], probs[best_idx], dict(zip(classes, probs))


def main():
    default_ckpt = ROOT_DIR / "weights" / "best_animal_face_cnn.pth"

    parser = argparse.ArgumentParser(
        description="Classify animal face images as cat, dog, or wild using the trained CNN."
    )
    parser.add_argument(
        "images",
        nargs="+",
        type=Path,
        help="One or more image file paths to classify.",
    )
    parser.add_argument(
        "--model",
        type=Path,
        default=default_ckpt,
        help=f"Path to .pth checkpoint (default: {default_ckpt}).",
    )
    parser.add_argument(
        "--cpu",
        action="store_true",
        help="Force CPU inference even if CUDA is available.",
    )
    args = parser.parse_args()

    if not args.model.is_file():
        raise FileNotFoundError(f"Checkpoint not found: {args.model}")

    device = torch.device("cpu" if args.cpu or not torch.cuda.is_available() else "cuda")
    model, classes, eval_transform = load_model(args.model, device)

    for img_path in args.images:
        if not img_path.is_file():
            print(f"[SKIP] File not found: {img_path}")
            continue
        label, conf, probs = predict_image(img_path, model, classes, eval_transform, device)
        details = ", ".join(f"{cls}: {p * 100:.2f}%" for cls, p in probs.items())
        print(f"{img_path} -> {label} ({conf * 100:.2f}%) | {details}")


if __name__ == "__main__":
    main()
