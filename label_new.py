"""标注工具：用现有模型给你的新照片做预标注，人工改几笔后并进训练集。

流程：
  1. 把照片放进 new_photos/
  2. python label_new.py            用模型自动预标注（写到 new_photos/labels/）
  3. python label_new.py --review   生成 annotated_*.jpg 预览，检查框对不对
  4. 手工改 new_photos/labels/*.txt —— 每行 `class_id cx cy w h`（归一化 0~1）
  5. python label_new.py --merge    拷进 datasets/train/
  6. python train.py --epochs 100 --name fruit-detector-v3
"""

import argparse
import os
import shutil
from pathlib import Path

import maturity

BASE = Path(__file__).parent
NEW_DIR = BASE / "new_photos"
LABELS_DIR = NEW_DIR / "labels"
TRAIN_IMG = BASE / "datasets" / "train" / "images"
TRAIN_LBL = BASE / "datasets" / "train" / "labels"
IMG_EXT = (".jpg", ".jpeg", ".png", ".bmp", ".webp")


def photos():
    if not NEW_DIR.exists():
        return []
    return sorted(f for f in NEW_DIR.iterdir()
                  if f.suffix.lower() in IMG_EXT and not f.name.startswith("annotated_"))


def auto_label(model_path: str, conf: float):
    from ultralytics import YOLO

    NEW_DIR.mkdir(exist_ok=True)
    files = photos()
    if not files:
        print("把照片放进 %s 后再运行" % NEW_DIR)
        return

    LABELS_DIR.mkdir(parents=True, exist_ok=True)
    model = maturity.apply_names(YOLO(model_path))
    print("预标注 %d 张……" % len(files))
    for f in files:
        r = model(str(f), conf=conf, verbose=False)[0]
        h, w = r.orig_shape[:2]
        lines, hits = [], []
        for box in (r.boxes if r.boxes is not None else []):
            cls_id = int(box.cls[0])
            x1, y1, x2, y2 = box.xyxy[0].tolist()
            lines.append("%d %.6f %.6f %.6f %.6f" % (
                cls_id, (x1 + x2) / 2 / w, (y1 + y2) / 2 / h, (x2 - x1) / w, (y2 - y1) / h))
            hits.append("%s(%.0f%%)" % (maturity.NAMES_CN[cls_id], float(box.conf[0]) * 100))
        (LABELS_DIR / (f.stem + ".txt")).write_text("\n".join(lines) + ("\n" if lines else ""),
                                                    encoding="utf-8")
        print("  %-28s %s" % (f.name, ", ".join(hits) or "没检测到，需要手标"))

    print("\n下一步：python label_new.py --review")


def review():
    import cv2

    files = photos()
    if not files:
        print("把照片放进 %s 后再运行" % NEW_DIR)
        return
    made = 0
    for f in files:
        lbl = LABELS_DIR / (f.stem + ".txt")
        if not lbl.exists():
            continue
        img = cv2.imread(str(f))
        if img is None:
            continue
        h, w = img.shape[:2]
        for line in lbl.read_text(encoding="utf-8").splitlines():
            parts = line.split()
            if len(parts) < 5:
                continue
            cls_id = int(parts[0])
            cx, cy, bw, bh = map(float, parts[1:5])
            p1 = (int((cx - bw / 2) * w), int((cy - bh / 2) * h))
            p2 = (int((cx + bw / 2) * w), int((cy + bh / 2) * h))
            color = maturity.color_of(cls_id)
            cv2.rectangle(img, p1, p2, color, 2)
            cv2.putText(img, maturity.NAMES_CN[cls_id], (p1[0], p1[1] - 5),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.6, color, 2)
        cv2.imwrite(str(NEW_DIR / ("annotated_" + f.name)), img)
        made += 1
    print("已生成 %d 张预览图（new_photos/annotated_*.jpg），标错的改对应 .txt 后 --merge" % made)


def merge():
    files = photos()
    n = 0
    for f in files:
        lbl = LABELS_DIR / (f.stem + ".txt")
        if lbl.exists():
            shutil.copy2(f, TRAIN_IMG / ("my_" + f.name))
            shutil.copy2(lbl, TRAIN_LBL / ("my_" + lbl.name))
            n += 1
    print("已并入训练集 %d 张，当前 train/images 共 %d 张" % (n, len(os.listdir(TRAIN_IMG))))
    print("重新训练：python train.py --epochs 100 --name fruit-detector-v3")


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description="草莓照片预标注 / 检查 / 合并")
    ap.add_argument("--review", action="store_true", help="生成标注预览图")
    ap.add_argument("--merge", action="store_true", help="并入 datasets/train")
    ap.add_argument("--model", default="weights/best.pt")
    ap.add_argument("--conf", type=float, default=0.35)
    args = ap.parse_args()

    if args.merge:
        merge()
    elif args.review:
        review()
    else:
        auto_label(args.model, args.conf)
