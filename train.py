"""训练脚本：YOLOv8 检测 3 类成熟度（fullripe / semiripe / unripe）。

    python train.py                                   # 默认 100 轮，yolov8n，640px
    python train.py --model yolov8s.pt --epochs 200 --name v2
    python train.py --device cpu --workers 0          # 没显卡 / Windows 上跑不动多进程时

产出在 runs/train/<name>/：weights/best.pt、results.csv、各种曲线图。
"""

import argparse
import os

import torch
from ultralytics import YOLO


def main():
    ap = argparse.ArgumentParser(description="训练草莓成熟度检测模型")
    ap.add_argument("--data", default="datasets/data.yaml")
    ap.add_argument("--model", default="yolov8n.pt",
                    help="预训练权重：yolov8n/s/m/l.pt（n 最快，l 最准）")
    ap.add_argument("--epochs", type=int, default=100)
    ap.add_argument("--imgsz", type=int, default=640)
    ap.add_argument("--batch", type=int, default=16)
    ap.add_argument("--device", default="", help="留空自动选；也可写 0、cpu")
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--patience", type=int, default=30, help="多少轮没提升就早停")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--project", default="runs/train")
    ap.add_argument("--name", default="fruit-detector")
    args = ap.parse_args()

    if torch.cuda.is_available():
        print("GPU: %s (%.1f GB)" % (torch.cuda.get_device_name(0),
                                     torch.cuda.get_device_properties(0).total_memory / 1e9))
    else:
        print("没检测到 GPU，将用 CPU 训练（很慢）")

    if not os.path.exists(args.data):
        raise SystemExit("找不到数据集配置: %s" % args.data)

    model = YOLO(args.model)
    res = model.train(
        data=args.data,
        epochs=args.epochs,
        imgsz=args.imgsz,
        batch=args.batch,
        device=args.device or None,
        workers=args.workers,
        patience=args.patience,
        seed=args.seed,
        project=os.path.abspath(args.project),
        name=args.name,
        val=True,
        plots=True,
        amp=False,
        # 数据增强：田间照片光照/角度差异大，水平翻转和轻微旋转收益最明显
        fliplr=0.5,
        flipud=0.3,
        degrees=10.0,
        mosaic=1.0,
        mixup=0.1,
    )

    best = os.path.join(str(getattr(res, "save_dir", os.path.join(args.project, args.name))),
                        "weights", "best.pt")
    print("\n最佳权重: %s" % best)
    print("接着跑: python predict.py samples --model %s" % best)


if __name__ == "__main__":
    main()
