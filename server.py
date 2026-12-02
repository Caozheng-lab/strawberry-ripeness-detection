"""FastAPI 服务：给 website/index.html 提供真实推理接口。

    python server.py                       # http://127.0.0.1:7860
    python server.py --model weights/best.pt --port 8000

接口：
    POST /api/predict   multipart 上传字段 file，返回归一化框 + 各类计数
    GET  /api/health    健康检查
"""

import argparse
import io
import os

import cv2
import numpy as np
import uvicorn
from fastapi import FastAPI, File, UploadFile
from fastapi.responses import HTMLResponse, JSONResponse
from fastapi.staticfiles import StaticFiles
from PIL import Image
from ultralytics import YOLO

import maturity

MIN_CONF = 0.35          # 低于该置信度的框直接丢弃
WEBSITE_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "website")


def create_app(model_path: str) -> FastAPI:
    model = maturity.apply_names(YOLO(model_path))
    app = FastAPI(title="草莓成熟度检测 API")

    @app.post("/api/predict")
    async def predict(file: UploadFile = File(...)):
        contents = await file.read()
        pil = Image.open(io.BytesIO(contents)).convert("RGB")
        img = cv2.cvtColor(np.array(pil), cv2.COLOR_RGB2BGR)

        result = model(img, conf=MIN_CONF, verbose=False)[0]

        boxes = []
        counts = {}
        for box in (result.boxes if result.boxes is not None else []):
            conf = float(box.conf[0])
            if conf < MIN_CONF:
                continue
            x1, y1, x2, y2 = box.xyxy[0].tolist()
            cls_id = int(box.cls[0])
            name = maturity.NAMES.get(cls_id, str(cls_id))
            boxes.append({
                "x": x1 / pil.width,
                "y": y1 / pil.height,
                "w": (x2 - x1) / pil.width,
                "h": (y2 - y1) / pil.height,
                "class_id": cls_id,
                "class_name": name,
                "label_cn": maturity.NAMES_CN.get(cls_id, ""),
                "confidence": round(conf, 4),
            })
            counts[name] = counts.get(name, 0) + 1

        return JSONResponse({
            "total": len(boxes),
            "counts": counts,
            "boxes": boxes,
            "min_confidence": MIN_CONF,
        })

    @app.get("/api/health")
    async def health():
        return {"status": "ok", "model": os.path.basename(model_path),
                "classes": maturity.NAMES}

    @app.get("/", response_class=HTMLResponse)
    async def index():
        html_path = os.path.join(WEBSITE_DIR, "index.html")
        if not os.path.exists(html_path):
            return HTMLResponse("<h1>website/index.html not found</h1>", status_code=404)
        with open(html_path, "r", encoding="utf-8") as f:
            html = f.read()
        # 前后端同源，接口用相对路径即可
        return HTMLResponse(html.replace("</head>", '<script>window.API_BASE = "";</script></head>'))

    if os.path.isdir(WEBSITE_DIR):
        app.mount("/static", StaticFiles(directory=WEBSITE_DIR), name="static")

    return app


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description="草莓成熟度检测 API 服务")
    ap.add_argument("--model", default="weights/best.pt")
    ap.add_argument("--port", type=int, default=7860)
    ap.add_argument("--host", default="127.0.0.1")
    args = ap.parse_args()

    print("模型: %s" % args.model)
    uvicorn.run(create_app(args.model), host=args.host, port=args.port)
