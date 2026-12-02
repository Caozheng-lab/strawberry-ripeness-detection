"""命令行推理：对单张图或整个文件夹跑成熟度检测，结果图存到 runs/predict。

    python predict.py samples                     # 跑整目录
    python predict.py samples/sample_01.jpg        # 跑单张
    python predict.py 我的照片 --conf 0.5 --out 输出
"""

import argparse
import os
from pathlib import Path

import cv2
from ultralytics import YOLO

import maturity

IMG_EXT = (".jpg", ".jpeg", ".png", ".bmp", ".webp")


def collect(source: str):
    p = Path(source)
    if p.is_file():
        return [p]
    if not p.exists():
        raise SystemExit("找不到输入: %s" % source)
    return sorted(f for f in p.rglob("*") if f.suffix.lower() in IMG_EXT)


def main():
    ap = argparse.ArgumentParser(description="草莓成熟度检测推理")
    ap.add_argument("source", help="图片或图片目录")
    ap.add_argument("--model", default="weights/best.pt")
    ap.add_argument("--conf", type=float, default=0.35)
    ap.add_argument("--out", default="runs/predict")
    ap.add_argument("--no-save", action="store_true", help="只打印统计，不写结果图")
    args = ap.parse_args()

    files = collect(args.source)
    if not files:
        raise SystemExit("目录里没有图片: %s" % args.source)

    model = maturity.apply_names(YOLO(args.model))
    os.makedirs(args.out, exist_ok=True)

    total = {name: 0 for name in maturity.NAMES.values()}
    for f in files:
        res = model(str(f), conf=args.conf, verbose=False)[0]
        counts = {}
        for c in res.boxes.cls.tolist() if res.boxes is not None else []:
            name = maturity.NAMES[int(c)]
            counts[name] = counts.get(name, 0) + 1
            total[name] += 1
        detail = "  ".join("%s=%d" % (k, v) for k, v in sorted(counts.items()))
        print("%-40s %s" % (f.name, detail or "未检测到"))
        if not args.no_save:
            cv2.imwrite(os.path.join(args.out, f.stem + "_pred.jpg"), res.plot(line_width=2))

    print("\n合计 %d 张图，检测到 %d 个果实" % (len(files), sum(total.values())))
    for name in ("fullripe", "semiripe", "unripe"):
        print("  %-9s %d" % (name, total[name]))
    if not args.no_save:
        print("结果图已写入: %s" % os.path.abspath(args.out))


if __name__ == "__main__":
    main()
