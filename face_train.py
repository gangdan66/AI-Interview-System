import argparse
import json
import os
import random
import shutil
from datetime import datetime
from pathlib import Path

import torch
import torch.nn as nn
from torch.utils.data import DataLoader, random_split
from torchvision import datasets, models, transforms
from tqdm import tqdm


SUPPORTED_MODELS = [
    "resnet18",
    "resnet34",
    "resnet50",
    "mobilenet_v2",
    "googlenet",
    "yolov8n",
]


def set_seed(seed: int):
    random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def get_run_dir(model_name: str, base_dir: Path) -> Path:
    model_dir = base_dir / "train" / model_name
    model_dir.mkdir(parents=True, exist_ok=True)
    run_name = datetime.now().strftime("exp_%Y%m%d_%H%M%S")
    run_dir = model_dir / run_name
    run_dir.mkdir(parents=True, exist_ok=True)
    return run_dir


def build_model(model_name: str, num_classes: int):
    if model_name == "resnet18":
        model = models.resnet18(weights=models.ResNet18_Weights.DEFAULT)
        model.fc = nn.Linear(model.fc.in_features, num_classes)
    elif model_name == "resnet34":
        model = models.resnet34(weights=models.ResNet34_Weights.DEFAULT)
        model.fc = nn.Linear(model.fc.in_features, num_classes)
    elif model_name == "resnet50":
        model = models.resnet50(weights=models.ResNet50_Weights.DEFAULT)
        model.fc = nn.Linear(model.fc.in_features, num_classes)
    elif model_name == "mobilenet_v2":
        model = models.mobilenet_v2(weights=models.MobileNet_V2_Weights.DEFAULT)
        model.classifier[1] = nn.Linear(model.classifier[1].in_features, num_classes)
    elif model_name == "googlenet":
        model = models.googlenet(weights=models.GoogLeNet_Weights.DEFAULT, aux_logits=True)
        model.fc = nn.Linear(model.fc.in_features, num_classes)
        model.aux1.fc2 = nn.Linear(model.aux1.fc2.in_features, num_classes)
        model.aux2.fc2 = nn.Linear(model.aux2.fc2.in_features, num_classes)
    else:
        raise ValueError(f"不支持的模型: {model_name}")
    return model


def evaluate(model, loader, criterion, device):
    model.eval()
    total_loss = 0.0
    total_correct = 0
    total_count = 0
    with torch.no_grad():
        for images, labels in loader:
            images = images.to(device)
            labels = labels.to(device)
            outputs = model(images)
            if isinstance(outputs, tuple):
                outputs = outputs[0]
            loss = criterion(outputs, labels)
            preds = outputs.argmax(dim=1)
            total_loss += loss.item() * images.size(0)
            total_correct += (preds == labels).sum().item()
            total_count += images.size(0)
    return total_loss / max(total_count, 1), total_correct / max(total_count, 1)


def train_torch_models(args, run_dir: Path):
    train_root = Path(args.data_dir) / "train"
    transform_train = transforms.Compose([
        transforms.Resize((args.img_size, args.img_size)),
        transforms.RandomHorizontalFlip(),
        transforms.RandomRotation(15),
        transforms.ColorJitter(brightness=0.2, contrast=0.2),
        transforms.ToTensor(),
        transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225]),
    ])
    transform_val = transforms.Compose([
        transforms.Resize((args.img_size, args.img_size)),
        transforms.ToTensor(),
        transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225]),
    ])

    full_ds = datasets.ImageFolder(train_root, transform=transform_train)
    class_names = full_ds.classes
    val_size = int(len(full_ds) * args.val_ratio)
    train_size = len(full_ds) - val_size
    train_ds, val_ds = random_split(full_ds, [train_size, val_size])
    val_ds.dataset.transform = transform_val

    train_loader = DataLoader(train_ds, batch_size=args.batch_size, shuffle=True, num_workers=args.num_workers)
    val_loader = DataLoader(val_ds, batch_size=args.batch_size, shuffle=False, num_workers=args.num_workers)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = build_model(args.model, num_classes=len(class_names)).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=1e-4)
    criterion = nn.CrossEntropyLoss()
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(optimizer, mode="min", factor=0.5, patience=2)

    best_acc = 0.0
    history = []
    for epoch in range(1, args.epochs + 1):
        model.train()
        pbar = tqdm(train_loader, desc=f"Epoch {epoch}/{args.epochs}")
        train_loss_sum = 0.0
        train_count = 0
        for images, labels in pbar:
            images = images.to(device)
            labels = labels.to(device)
            optimizer.zero_grad()
            outputs = model(images)
            if args.model == "googlenet" and isinstance(outputs, tuple):
                main_out, aux2, aux1 = outputs
                loss = criterion(main_out, labels) + 0.3 * criterion(aux1, labels) + 0.3 * criterion(aux2, labels)
                logits = main_out
            else:
                if isinstance(outputs, tuple):
                    outputs = outputs[0]
                loss = criterion(outputs, labels)
                logits = outputs
            loss.backward()
            optimizer.step()

            train_loss_sum += loss.item() * images.size(0)
            train_count += images.size(0)
            pbar.set_postfix(loss=f"{loss.item():.4f}", lr=f"{optimizer.param_groups[0]['lr']:.6f}")

        train_loss = train_loss_sum / max(train_count, 1)
        val_loss, val_acc = evaluate(model, val_loader, criterion, device)
        scheduler.step(val_loss)
        history.append({
            "epoch": epoch,
            "train_loss": round(train_loss, 6),
            "val_loss": round(val_loss, 6),
            "val_acc": round(val_acc, 6),
            "lr": round(float(optimizer.param_groups[0]["lr"]), 8),
        })
        print(f"[Epoch {epoch}] train_loss={train_loss:.4f} val_loss={val_loss:.4f} val_acc={val_acc:.4f}")

        ckpt = {
            "model_name": args.model,
            "img_size": args.img_size,
            "class_names": class_names,
            "model_state": model.state_dict(),
            "epoch": epoch,
            "val_acc": val_acc,
            "args": vars(args),
        }
        torch.save(ckpt, run_dir / "last.pt")
        if val_acc > best_acc:
            best_acc = val_acc
            torch.save(ckpt, run_dir / "best.pt")

    with open(run_dir / "history.json", "w", encoding="utf-8") as f:
        json.dump(history, f, ensure_ascii=False, indent=2)
    with open(run_dir / "train_args.json", "w", encoding="utf-8") as f:
        json.dump(vars(args), f, ensure_ascii=False, indent=2)
    print(f"训练完成，最佳验证准确率: {best_acc:.4f}")
    print(f"模型输出目录: {run_dir}")


def _link_or_copy(src: Path, dst: Path):
    dst.parent.mkdir(parents=True, exist_ok=True)
    try:
        if dst.exists():
            return
        os.link(src, dst)
    except Exception:
        shutil.copy2(src, dst)


def prepare_yolo_cls_dataset(data_dir: Path, out_dir: Path, val_ratio: float, seed: int):
    random.seed(seed)
    train_src = data_dir / "train"
    test_src = data_dir / "test"
    yolo_data = out_dir / "_yolo_data"
    if yolo_data.exists():
        shutil.rmtree(yolo_data)

    for cls_dir in sorted([p for p in train_src.iterdir() if p.is_dir()]):
        imgs = [p for p in cls_dir.iterdir() if p.is_file()]
        random.shuffle(imgs)
        split_idx = max(1, int(len(imgs) * (1 - val_ratio)))
        train_imgs = imgs[:split_idx]
        val_imgs = imgs[split_idx:]
        if not val_imgs:
            val_imgs = train_imgs[-1:]
            train_imgs = train_imgs[:-1]

        for p in train_imgs:
            _link_or_copy(p, yolo_data / "train" / cls_dir.name / p.name)
        for p in val_imgs:
            _link_or_copy(p, yolo_data / "val" / cls_dir.name / p.name)

    if test_src.exists():
        for cls_dir in sorted([p for p in test_src.iterdir() if p.is_dir()]):
            for p in cls_dir.iterdir():
                if p.is_file():
                    _link_or_copy(p, yolo_data / "test" / cls_dir.name / p.name)

    return yolo_data


def train_yolov8n(args, run_dir: Path):
    try:
        from ultralytics import YOLO  # pyright: ignore[reportMissingImports]
    except ImportError as e:
        raise RuntimeError("训练 yolov8n 需要安装 ultralytics：pip install ultralytics") from e

    yolo_data = prepare_yolo_cls_dataset(Path(args.data_dir), run_dir, args.val_ratio, args.seed)
    model = YOLO("yolov8n-cls.pt")
    model.train(
        data=str(yolo_data),
        epochs=args.epochs,
        imgsz=args.img_size,
        batch=args.batch_size,
        lr0=args.lr,
        workers=args.num_workers,
        project=str(run_dir),
        name="weights",
    )
    with open(run_dir / "train_args.json", "w", encoding="utf-8") as f:
        json.dump(vars(args), f, ensure_ascii=False, indent=2)
    print(f"yolov8n 训练完成，输出目录: {run_dir}")


def parse_args():
    parser = argparse.ArgumentParser(description="表情分类模型训练（支持多模型）")
    parser.add_argument("--model", type=str, default="resnet18", choices=SUPPORTED_MODELS)
    parser.add_argument("--data-dir", type=str, default="archive")
    parser.add_argument("--out-dir", type=str, default="emotion_model")
    parser.add_argument("--img-size", type=int, default=224)
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--epochs", type=int, default=30)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--num-workers", type=int, default=4)
    parser.add_argument("--val-ratio", type=float, default=0.2)
    parser.add_argument("--seed", type=int, default=42)
    return parser.parse_args()


def main():
    args = parse_args()
    set_seed(args.seed)
    run_dir = get_run_dir(args.model, Path(args.out_dir))

    if args.model == "yolov8n":
        train_yolov8n(args, run_dir)
    else:
        train_torch_models(args, run_dir)


if __name__ == "__main__":
    main()
  