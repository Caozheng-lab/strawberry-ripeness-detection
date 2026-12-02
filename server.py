"""FastAPI 服务：给 website/index.html 提供真实推理接口。

    python server.py                       # http://127.0.0.1:7860
    python server.py --model weights/best.pt --seg-model weights/best-seg.pt --port 8000

接口：
    POST /api/predict?mode=detect|seg   multipart 上传字段 file
        detect：归一化框 + 各类计数
        seg：额外返回掩膜多边形（归一化）+ 半透明叠加图（data URL）
    GET  /api/health    健康检查（含已加载的模型）
"""

import argparse
import base64
import io
import os

import cv2
import numpy as np
import uvicorn
from fastapi import FastAPI, File, Query, UploadFile
from fastapi.responses import HTMLResponse, JSONResponse
from fastapi.staticfiles import StaticFiles
from PIL import Image
from ultralytics import YOLO

import maturity
import predict_seg

MIN_CONF = 0.35          # 低于该置信度的框直接丢弃
WEBSITE_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "website")


def create_app(model_path: str, seg_path: str = "weights/best-seg.pt") -> FastAPI:
    models = {"detect": maturity.apply_names(YOLO(model_path))}
    if seg_path and os.path.exists(seg_path):
        models["seg"] = maturity.apply_names(YOLO(seg_path))

    app = FastAPI(title="草莓成熟度检测 API")

    @app.post("/api/predict")
    async def predict(file: UploadFile = File(...), mode: str = Query("detect")):
        if mode not in models:
            return JSONResponse({"error": f"未加载 {mode} 模型，服务只提供：{', '.join(models)}"},
                                status_code=400)

        model = models[mode]
        contents = await file.read()
        pil = Image.open(io.BytesIO(contents)).convert("RGB")
        img = cv2.cvtColor(np.array(pil), cv2.COLOR_RGB2BGR)

        result = model(img, conf=MIN_CONF, verbose=False, retina_masks=(mode == "seg"))[0]

        boxes = []
        masks = []
        counts = {}
        polys = result.masks.xy if (mode == "seg" and result.masks is not None) else None
        for i, box in enumerate(result.boxes if result.boxes is not None else []):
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

            if polys is not None and i < len(polys) and polys[i] is not None and len(polys[i]) >= 3:
                pts = np.asarray(polys[i], dtype=np.float32).reshape(-1, 2)
                masks.append({
                    "class_id": cls_id,
                    "class_name": name,
                    "label_cn": maturity.NAMES_CN.get(cls_id, ""),
                    "confidence": round(conf, 4),
                    "area": int(cv2.contourArea(pts.reshape(-1, 1, 2))),
                    "points": [[round(float(px) / pil.width, 4), round(float(py) / pil.height, 4)]
                               for px, py in pts],
                })

        payload = {
            "mode": mode,
            "total": len(boxes),
            "counts": counts,
            "boxes": boxes,
            "min_confidence": MIN_CONF,
        }

        if mode == "seg":
            vis, _ = predict_seg.annotate(img, result, alpha=0.45, label="conf")
            ok, buf = cv2.imencode(".jpg", vis, [int(cv2.IMWRITE_JPEG_QUALITY), 90])
            payload["masks"] = masks
            payload["overlay"] = ("data:image/jpeg;base64,"
                                  + base64.b64encode(buf.tobytes()).decode()) if ok else None

        return JSONResponse(payload)

    @app.get("/api/health")
    async def health():
        return {"status": "ok", "models": list(models),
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
    ap.add_argument("--seg-model", default="weights/best-seg.pt",
                    help="分割权重；文件不存在时 /api/predict?mode=seg 会返回 400")
    ap.add_argument("--port", type=int, default=7860)
    ap.add_argument("--host", default="127.0.0.1")
    args = ap.parse_args()

    print("检测模型: %s" % args.model)
    print("分割模型: %s" % args.seg_model)
    uvicorn.run(create_app(args.model, args.seg_model), host=args.host, port=args.port)
