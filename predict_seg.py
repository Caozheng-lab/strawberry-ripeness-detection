"""命令行推理（实例分割）：把每颗果的掩膜画出来，结果图存到 runs/predict-seg。

    python predict_seg.py samples                  # 跑整目录
    python predict_seg.py samples/sample_01.jpg    # 跑单张
    python predict_seg.py 我的照片 --conf 0.5 --alpha 0.45

掩膜半透明填充 + 轮廓 + 框 + 类别/置信度，颜色沿用 maturity.py 的绿/橙/红。
"""

import argparse
import os
from pathlib import Path

import cv2
import numpy as np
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


def annotate(img, res, alpha=0.4, line_width=2, label="full"):
    """在原图上叠加掩膜、轮廓、框和标签，返回 (新图, 每个掩膜的像素面积)。

    label="full" 画「类别 置信度」；label="conf" 只画置信度（网页端用，避免小果实标签互相压住）；
    label="none" 不画任何文字。
    """
    out = img.copy()
    if res.boxes is None or len(res.boxes) == 0:
        return out, []

    polys = res.masks.xy if res.masks is not None else [None] * len(res.boxes)
    areas = []
    for poly, cls, conf, box in zip(polys, res.boxes.cls.tolist(), res.boxes.conf.tolist(),
                                    res.boxes.xyxy.tolist()):
        cls = int(cls)
        color = maturity.color_of(cls)
        if label == "full":
            text = "%s %.2f" % (maturity.NAMES[cls], conf)
        elif label == "conf":
            text = "%.0f%%" % (conf * 100)
        else:
            text = ""

        if poly is not None and len(poly) >= 3:
            pts = np.asarray(poly, dtype=np.int32).reshape(-1, 1, 2)
            overlay = out.copy()
            cv2.fillPoly(overlay, [pts], color)
            out = cv2.addWeighted(overlay, alpha, out, 1 - alpha, 0)
            cv2.polylines(out, [pts], True, color, line_width, cv2.LINE_AA)
            areas.append(float(cv2.contourArea(pts)))

        x1, y1, x2, y2 = [int(v) for v in box]
        cv2.rectangle(out, (x1, y1), (x2, y2), color, 1)

        # 标签：深色底 + 彩色字，避免压在草莓/叶子上看不清
        if text:
            font, fs, th = cv2.FONT_HERSHEY_SIMPLEX, 0.52, 1
            (tw, tht), base = cv2.getTextSize(text, font, fs, th)
            tx = min(max(x1, 0), max(out.shape[1] - tw - 4, 0))
            ty = y1 - 6 if y1 - 6 > tht + 4 else y1 + tht + 4
            cv2.rectangle(out, (tx - 2, ty - tht - 3), (tx + tw + 3, ty + base), (25, 25, 25), -1)
            cv2.putText(out, text, (tx, ty), font, fs, color, th, cv2.LINE_AA)

    return out, areas


def main():
    ap = argparse.ArgumentParser(description="草莓成熟度实例分割推理")
    ap.add_argument("source", help="图片或图片目录")
    ap.add_argument("--model", default="weights/best-seg.pt")
    ap.add_argument("--conf", type=float, default=0.35)
    ap.add_argument("--alpha", type=float, default=0.4, help="掩膜透明度 0~1")
    ap.add_argument("--out", default="runs/predict-seg")
    ap.add_argument("--no-save", action="store_true", help="只打印统计，不写结果图")
    args = ap.parse_args()

    files = collect(args.source)
    if not files:
        raise SystemExit("目录里没有图片: %s" % args.source)
    if not 0 < args.alpha <= 1:
        raise SystemExit("--alpha 要在 (0, 1] 之间")

    model = maturity.apply_names(YOLO(args.model))
    os.makedirs(args.out, exist_ok=True)

    total = {name: 0 for name in maturity.NAMES.values()}
    total_area = 0.0
    for f in files:
        res = model(str(f), conf=args.conf, retina_masks=True, verbose=False)[0]
        counts = {}
        if res.boxes is not None:
            for c in res.boxes.cls.tolist():
                name = maturity.NAMES[int(c)]
                counts[name] = counts.get(name, 0) + 1
                total[name] += 1

        img = cv2.imread(str(f))
        if img is None:
            print("%-40s 读不出来，跳过" % f.name)
            continue
        vis, areas = annotate(img, res, alpha=args.alpha)
        total_area += sum(areas)
        detail = "  ".join("%s=%d" % (k, v) for k, v in sorted(counts.items()))
        print("%-40s %-34s 掩膜面积 %d px" % (f.name, detail or "未检出", int(sum(areas))))
        if not args.no_save:
            cv2.imwrite(os.path.join(args.out, f.stem + "_seg.jpg"), vis)

    n = sum(total.values())
    print("\n合计 %d 张图，分割出 %d 个果实" % (len(files), n))
    for name in ("fullripe", "semiripe", "unripe"):
        print("  %-9s %d" % (name, total[name]))
    if n:
        print("平均掩膜面积: %d px（掩膜像素总和 %d）" % (int(total_area / n), int(total_area)))
    if not args.no_save:
        print("结果图已写入: %s" % os.path.abspath(args.out))


if __name__ == "__main__":
    main()
