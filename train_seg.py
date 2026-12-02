"""训练脚本：YOLOv8 实例分割 3 类成熟度（fullripe / semiripe / unripe）。

数据沿用 datasets/ 里 Roboflow 导出的多边形标签，不用重新标；模型换成 -seg 后
ultralytics 直接把多边形当掩膜监督，检测头同时输出框。

    python train_seg.py                                  # 默认 100 轮，yolov8n-seg，640px
    python train_seg.py --model yolov8s-seg.pt --epochs 200 --name seg-v2
    python train_seg.py --device cpu --workers 0         # 没显卡 / Windows 多进程报错时

产出在 runs/train-seg/<name>/：weights/best.pt、results.csv、mask 曲线图。
"""

import argparse
import os

import torch
from ultralytics import YOLO


def main():
    ap = argparse.ArgumentParser(description="训练草莓成熟度实例分割模型")
    ap.add_argument("--data", default="datasets/data.yaml")
    ap.add_argument("--model", default="yolov8n-seg.pt",
                    help="预训练权重：yolov8n-seg/s-seg/m-seg（n 最快，m 最准）")
    ap.add_argument("--epochs", type=int, default=100)
    ap.add_argument("--imgsz", type=int, default=640)
    ap.add_argument("--batch", type=int, default=16)
    ap.add_argument("--device", default="", help="留空自动选；也可写 0、cpu")
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--patience", type=int, default=30, help="多少轮没提升就早停")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--project", default="runs/train-seg")
    ap.add_argument("--name", default="fruit-seg")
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
        # 和检测分支保持同一套增强，方便对比两个任务的指标
        fliplr=0.5,
        flipud=0.3,
        degrees=10.0,
        mosaic=1.0,
        mixup=0.1,
    )

    # project 传绝对路径，避免 ultralytics 再拼一层 runs/<task>/；这里仍按实际 save_dir 取
    save_dir = getattr(res, "save_dir", os.path.join(args.project, args.name))
    best = os.path.join(str(save_dir), "weights", "best.pt")
    print("\n最佳权重: %s" % best)
    print("接着跑: python predict_seg.py samples --model %s" % best)


if __name__ == "__main__":
    main()
