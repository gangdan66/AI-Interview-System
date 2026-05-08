import argparse
import json
from pathlib import Path

import matplotlib.pyplot as plt
import seaborn as sns
import torch
import torch.nn as nn
from sklearn.metrics import classification_report, confusion_matrix
from torch.utils.data import DataLoader
from torchvision import datasets, models, transforms


def build_model(model_name: str, num_classes: int):
    if model_name == "resnet18":
        model = models.resnet18(weights=None)
        model.fc = nn.Linear(model.fc.in_features, num_classes)
    elif model_name == "resnet34":
        model = models.resnet34(weights=None)
        model.fc = nn.Linear(model.fc.in_features, num_classes)
    elif model_name == "resnet50":
        model = models.resnet50(weights=None)
        model.fc = nn.Linear(model.fc.in_features, num_classes)
    elif model_name == "mobilenet_v2":
        model = models.mobilenet_v2(weights=None)
        model.classifier[1] = nn.Linear(model.classifier[1].in_features, num_classes)
    elif model_name == "googlenet":
        model = models.googlenet(weights=None, aux_logits=False)
        model.fc = nn.Linear(model.fc.in_features, num_classes)
    else:
        raise ValueError(f"不支持的模型: {model_name}")
    return model


def evaluate_torch(args):
    ckpt_path = Path(args.checkpoint)
    out_dir = ckpt_path.parent / "test_eval"
    out_dir.mkdir(parents=True, exist_ok=True)

    ckpt = torch.load(ckpt_path, map_location="cpu")
    model_name = ckpt.get("model_name", args.model)
    class_names = ckpt.get("class_names")

    transform = transforms.Compose([
        transforms.Resize((args.img_size, args.img_size)),
        transforms.ToTensor(),
        transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225]),
    ])
    test_ds = datasets.ImageFolder(Path(args.data_dir) / "test", transform=transform)
    if class_names is None:
        class_names = test_ds.classes
    test_loader = DataLoader(test_ds, batch_size=args.batch_size, shuffle=False, num_workers=args.num_workers)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = build_model(model_name, num_classes=len(class_names)).to(device)
    model.load_state_dict(ckpt["model_state"])
    model.eval()

    ys, ps = [], []
    with torch.no_grad():
        for images, labels in test_loader:
            images = images.to(device)
            outputs = model(images)
            if isinstance(outputs, tuple):
                outputs = outputs[0]
            preds = outputs.argmax(dim=1).cpu().tolist()
            ys.extend(labels.tolist())
            ps.extend(preds)

    report = classification_report(ys, ps, target_names=class_names, digits=4)
    cm = confusion_matrix(ys, ps)
    print(report)

    with open(out_dir / "classification_report.txt", "w", encoding="utf-8") as f:
        f.write(report)
    with open(out_dir / "test_meta.json", "w", encoding="utf-8") as f:
        json.dump({
            "checkpoint": str(ckpt_path),
            "model": model_name,
            "img_size": args.img_size,
            "batch_size": args.batch_size,
        }, f, ensure_ascii=False, indent=2)

    plt.figure(figsize=(10, 8))
    sns.heatmap(cm, annot=True, fmt="d", cmap="Blues", xticklabels=class_names, yticklabels=class_names)
    plt.xlabel("Predicted Label")
    plt.ylabel("True Label")
    plt.title("Confusion Matrix")
    plt.tight_layout()
    plt.savefig(out_dir / "confusion_matrix.png", dpi=180)
    plt.close()
    print(f"测试结果已保存到: {out_dir}")


def evaluate_yolov8n(args):
    try:
        from ultralytics import YOLO  # pyright: ignore[reportMissingImports]
    except ImportError as e:
        raise RuntimeError("测试 yolov8n 需要安装 ultralytics：pip install ultralytics") from e

    ckpt_path = Path(args.checkpoint)
    out_dir = ckpt_path.parent / "test_eval"
    out_dir.mkdir(parents=True, exist_ok=True)

    model = YOLO(str(ckpt_path))
    metrics = model.val(data=str(Path(args.data_dir)), split="test", imgsz=args.img_size, batch=args.batch_size)

    with open(out_dir / "yolo_test_metrics.txt", "w", encoding="utf-8") as f:
        f.write(str(metrics))
    print(f"YOLO 测试结果已保存到: {out_dir / 'yolo_test_metrics.txt'}")


def parse_args():
    parser = argparse.ArgumentParser(description="表情分类模型测试（支持多模型）")
    parser.add_argument("--checkpoint", type=str, required=True, help="模型权重路径（.pt）")
    parser.add_argument("--model", type=str, default="resnet18")
    parser.add_argument("--data-dir", type=str, default="archive")
    parser.add_argument("--img-size", type=int, default=224)
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--num-workers", type=int, default=4)
    return parser.parse_args()


def main():
    args = parse_args()
    if "yolov8" in args.model.lower() or "yolov8" in Path(args.checkpoint).name.lower():
        evaluate_yolov8n(args)
    else:
        evaluate_torch(args)


if __name__ == "__main__":
    main()