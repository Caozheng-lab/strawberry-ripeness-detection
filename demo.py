"""可视化 Demo（Gradio）：上传图片 / 摄像头拍照 → 检测框 + 成熟度统计。

    python demo.py                       # 打开 http://127.0.0.1:7860
    python demo.py --share               # 顺便生成一个临时公网链接
"""

import argparse

import cv2
import gradio as gr
import numpy as np
from PIL import Image
from ultralytics import YOLO

import maturity


def draw(image: np.ndarray, result):
    """在图上画框 + 返回统计文本（颜色按成熟度，标签带中文）。"""
    img = image.copy()
    counts = {}
    boxes = result.boxes
    if boxes is not None:
        for box in boxes:
            x1, y1, x2, y2 = map(int, box.xyxy[0].tolist())
            cls_id = int(box.cls[0])
            conf = float(box.conf[0])
            color = maturity.color_of(cls_id)
            counts[cls_id] = counts.get(cls_id, 0) + 1

            cv2.rectangle(img, (x1, y1), (x2, y2), color, 3)
            text = "%s %.0f%%" % (maturity.NAMES_CN.get(cls_id, "?"), conf * 100)
            scale = max(0.5, min(1.2, (x2 - x1) / 150))
            (tw, th), _ = cv2.getTextSize(text, cv2.FONT_HERSHEY_SIMPLEX, scale, 2)
            cv2.rectangle(img, (x1, y1 - th - 8), (x1 + tw + 6, y1 - 2), color, -1)
            cv2.putText(img, text, (x1 + 3, y1 - 8),
                        cv2.FONT_HERSHEY_SIMPLEX, scale, (255, 255, 255), 2)

    lines = ["🍓 检测到 %d 个果实" % sum(counts.values())]
    for cls_id in sorted(counts):
        lines.append("  %s：%d 个" % (maturity.label_of(cls_id), counts[cls_id]))
    return img, "\n".join(lines)


def build(model_path: str):
    model = maturity.apply_names(YOLO(model_path))

    def predict(image, conf, iou):
        if image is None:
            return None, "⚠️ 请先上传图片"
        model.conf, model.iou = conf, iou
        result = model(np.array(image), verbose=False)[0]
        img, stats = draw(np.array(image), result)
        return Image.fromarray(img), stats

    with gr.Blocks(title="草莓成熟度识别") as demo:
        gr.Markdown("""
        # 🍓 草莓成熟度识别
        上传一张草莓照片，模型会框出每颗果实并判断**全熟 / 半熟 / 未熟**。
        """)
        with gr.Row():
            with gr.Column():
                image_in = gr.Image(label="📸 上传照片", type="pil", sources=["upload", "webcam"])
                with gr.Accordion("⚙️ 阈值设置", open=False):
                    conf = gr.Slider(0.1, 0.9, value=0.35, step=0.05, label="置信度阈值")
                    iou = gr.Slider(0.1, 0.9, value=0.45, step=0.05, label="NMS IoU")
                btn = gr.Button("🔍 开始识别", variant="primary")
            with gr.Column():
                image_out = gr.Image(label="📊 识别结果", type="pil")
                stats = gr.Textbox(label="📋 统计", lines=9, elem_classes=["stats-box"])

        btn.click(predict, [image_in, conf, iou], [image_out, stats])
        gr.Examples(examples=[[p] for p in ("samples/sample_01.jpg",
                                            "samples/sample_02.jpg",
                                            "samples/sample_03.jpg")],
                    inputs=image_in, label="💡 示例图片")
    return demo


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description="草莓成熟度识别 Demo")
    ap.add_argument("--model", default="weights/best.pt")
    ap.add_argument("--port", type=int, default=7860)
    ap.add_argument("--share", action="store_true", help="生成临时公网链接")
    args = ap.parse_args()

    app = build(args.model)
    app.queue(max_size=10)
    app.launch(server_port=args.port, share=args.share,
               theme=gr.themes.Soft(),
               css=".stats-box{font-size:18px;line-height:1.8}")
