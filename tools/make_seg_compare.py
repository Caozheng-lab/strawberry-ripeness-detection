"""生成 docs/assets/seg-compare.jpg：同一张图上的 原图 / 检测框 / 分割掩膜 三联对比。

    python tools/make_seg_compare.py            # 用 samples/ 前三张
    python tools/make_seg_compare.py --n 4

依赖两个权重：weights/best.pt（检测）、weights/best-seg.pt（分割）。
"""

import argparse
import os
import sys
from pathlib import Path

import cv2
import numpy as np
from ultralytics import YOLO

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import maturity            # noqa: E402
from predict import annotate as annotate_boxes   # noqa: E402
from predict_seg import annotate   # noqa: E402

TILE_W = 440


def fit(img, w=TILE_W):
    h = int(img.shape[0] * w / img.shape[1])
    return cv2.resize(img, (w, h), interpolation=cv2.INTER_AREA)


def header(img, text):
    bar = np.full((26, img.shape[1], 3), 30, dtype=np.uint8)
    cv2.putText(bar, text, (8, 19), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (255, 255, 255), 1, cv2.LINE_AA)
    return np.vstack([bar, img])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--det", default="weights/best.pt")
    ap.add_argument("--seg", default="weights/best-seg.pt")
    ap.add_argument("--src", default="samples")
    ap.add_argument("--n", type=int, default=3)
    ap.add_argument("--conf", type=float, default=0.35)
    ap.add_argument("--out", default="docs/assets/seg-compare.jpg")
    args = ap.parse_args()

    for w in (args.det, args.seg):
        if not os.path.exists(w):
            raise SystemExit("缺少权重: %s" % w)

    files = sorted(p for p in Path(args.src).iterdir() if p.suffix.lower() in (".jpg", ".jpeg", ".png"))[:args.n]

    det = maturity.apply_names(YOLO(args.det))
    seg = maturity.apply_names(YOLO(args.seg))

    rows = []
    for f in files:
        img = cv2.imread(str(f))
        if img is None:
            continue
        r_det = det(str(f), conf=args.conf, verbose=False)[0]
        r_seg = seg(str(f), conf=args.conf, retina_masks=True, verbose=False)[0]

        det_img = annotate_boxes(img, r_det)
        seg_img, _ = annotate(img, r_seg, alpha=0.45)
        n_det = 0 if r_det.boxes is None else len(r_det.boxes)
        n_seg = 0 if r_seg.boxes is None else len(r_seg.boxes)

        row = np.hstack([
            header(fit(img), "%s  original" % f.stem),
            header(fit(det_img), "detection  %d boxes" % n_det),
            header(fit(seg_img), "segmentation  %d masks" % n_seg),
        ])
        rows.append(row)

    if not rows:
        raise SystemExit("没有可用图片")
    hmax = max(r.shape[0] for r in rows)
    rows = [np.vstack([r, np.full((hmax - r.shape[0], r.shape[1], 3), 255, np.uint8)]) if r.shape[0] < hmax else r for r in rows]
    grid = np.vstack(rows)

    os.makedirs(os.path.dirname(args.out), exist_ok=True)
    cv2.imwrite(args.out, grid, [int(cv2.IMWRITE_JPEG_QUALITY), 90])
    print("写入 %s  (%dx%d, %.1f KB)" % (args.out, grid.shape[1], grid.shape[0],
                                        os.path.getsize(args.out) / 1024))


if __name__ == "__main__":
    main()
