"""生成 docs/assets/predictions.jpg：samples/ 四张图的检测结果横排拼接。

    python tools/make_predictions.py
    python tools/make_predictions.py --tile 480 --out docs/assets/predictions.jpg

用 predict.annotate 画框，保证和 README 的配色说明（绿=全熟 / 橙=半熟 / 红=未熟）一致。
"""

import argparse
import os
import sys
from pathlib import Path

import cv2
import numpy as np
from ultralytics import YOLO

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import maturity                       # noqa: E402
from predict import annotate          # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="weights/best.pt")
    ap.add_argument("--src", default="samples")
    ap.add_argument("--tile", type=int, default=480)
    ap.add_argument("--conf", type=float, default=0.35)
    ap.add_argument("--out", default="docs/assets/predictions.jpg")
    args = ap.parse_args()

    if not os.path.exists(args.model):
        raise SystemExit("缺少权重: %s" % args.model)

    files = sorted(p for p in Path(args.src).iterdir() if p.suffix.lower() in (".jpg", ".jpeg", ".png"))
    model = maturity.apply_names(YOLO(args.model))

    tiles = []
    for f in files:
        img = cv2.imread(str(f))
        if img is None:
            continue
        res = model(str(f), conf=args.conf, verbose=False)[0]
        vis = annotate(img, res)
        h = int(vis.shape[0] * args.tile / vis.shape[1])
        tiles.append(cv2.resize(vis, (args.tile, h), interpolation=cv2.INTER_AREA))

    if not tiles:
        raise SystemExit("没有可用图片")
    hmax = max(t.shape[0] for t in tiles)
    tiles = [np.vstack([t, np.full((hmax - t.shape[0], t.shape[1], 3), 255, np.uint8)])
             if t.shape[0] < hmax else t for t in tiles]
    grid = np.hstack(tiles)

    os.makedirs(os.path.dirname(args.out), exist_ok=True)
    cv2.imwrite(args.out, grid, [int(cv2.IMWRITE_JPEG_QUALITY), 90])
    print("写入 %s  (%dx%d, %.1f KB)" % (args.out, grid.shape[1], grid.shape[0],
                                        os.path.getsize(args.out) / 1024))


if __name__ == "__main__":
    main()
