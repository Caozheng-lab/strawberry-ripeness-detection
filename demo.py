"""可视化 Demo（Gradio）：上传图片 / 摄像头拍照 → 检测框或掩膜 + 成熟度统计。

    python demo.py                             # 检测权重，打开 http://127.0.0.1:7860
    python demo.py --model weights/best-seg.pt # 分割权重，额外画出果实掩膜
    python demo.py --share                     # 顺便生成一个临时公网链接
"""

import argparse

import cv2
import gradio as gr
import numpy as np
from PIL import Image
from ultralytics import YOLO

import maturity


def draw(image: np.ndarray, result):
    """在图上画掩膜/框 + 返回统计文本（颜色按成熟度，标签带中文）。

    加载的是分割权重时，先半透明填充掩膜再描轮廓；检测权重只画框。
    """
    img = image.copy()
    counts = {}
    boxes = result.boxes
    masks = getattr(result, "masks", None)
    polys = list(masks.xy) if (masks is not None and masks.xy is not None) else []
    cls_ids = boxes.cls.tolist() if boxes is not None else []
    is_seg = len(polys) > 0 and len(polys) == len(cls_ids)

    areas = []
    if is_seg:
        layer = img.copy()
        for poly, cls_id in zip(polys, cls_ids):
            if poly is None or len(poly) < 3:
                continue
            cid = int(cls_id)
            p = np.asarray(poly, dtype=np.int32)
            cv2.fillPoly(layer, [p], maturity.color_of(cid))
            areas.append(float(cv2.contourArea(p.reshape(-1, 1, 2)))
                         if p.size else 0.0)
        img = cv2.addWeighted(layer, 0.45, img, 0.55, 0)
        for poly, cls_id in zip(polys, cls_ids):
            if poly is None or len(poly) < 3:
                continue
            cv2.polylines(img, [np.asarray(poly, np.int32)], True,
                          maturity.color_of(int(cls_id)), 2, cv2.LINE_AA)

    if boxes is not None:
        for i, box in enumerate(boxes):
            x1, y1, x2, y2 = map(int, box.xyxy[0].tolist())
            cls_id = int(box.cls[0])
            conf = float(box.conf[0])
            color = maturity.color_of(cls_id)
            counts[cls_id] = counts.get(cls_id, 0) + 1

            if not is_seg:
                cv2.rectangle(img, (x1, y1), (x2, y2), color, 3)
            # OpenCV 的 putText 不支持中文，图上用英文类别，中文统计放右侧文本框
            text = "%s %.0f%%" % (maturity.NAMES.get(cls_id, "?"), conf * 100)
            scale = max(0.5, min(1.2, (x2 - x1) / 150))
            (tw, th), _ = cv2.getTextSize(text, cv2.FONT_HERSHEY_SIMPLEX, scale, 2)
            cv2.rectangle(img, (x1, y1 - th - 8), (x1 + tw + 6, y1 - 2), color, -1)
            cv2.putText(img, text, (x1 + 3, y1 - 8),
                        cv2.FONT_HERSHEY_SIMPLEX, scale, (255, 255, 255), 2)

    lines = ["🍓 检测到 %d 个果实" % sum(counts.values())]
    for cls_id in sorted(counts):
        lines.append("  %s：%d 个" % (maturity.label_of(cls_id), counts[cls_id]))
    if is_seg and areas:
        lines.append("  🎨 掩膜平均面积：%.0f px（分割）" % (sum(areas) / len(areas)))
    return img, "\n".join(lines)


def build(model_path: str):
    model = maturity.apply_names(YOLO(model_path))
    is_seg = getattr(model, "task", "") == "segment"

    def predict(image, conf, iou):
        if image is None:
            return None, "⚠️ 请先上传图片"
        model.conf, model.iou = conf, iou
        arr = np.array(image)
        result = model(arr, verbose=False, retina_masks=is_seg)[0]
        img, stats = draw(arr, result)
        return Image.fromarray(img), stats

    with gr.Blocks(title="草莓成熟度识别") as demo:
        gr.Markdown("""
        # 🍓 草莓成熟度识别
        上传一张草莓照片，模型会定位每颗果实并判断**全熟 / 半熟 / 未熟**。
        """ + ("\n当前加载：**实例分割**权重，会画出贴合果实轮廓的半透明掩膜。" if is_seg else ""))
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
    ap.add_argument("--model", default="weights/best.pt",
                    help="权重路径；传 weights/best-seg.pt 即切换为实例分割演示")
    ap.add_argument("--port", type=int, default=7860)
    ap.add_argument("--share", action="store_true", help="生成临时公网链接")
    args = ap.parse_args()

    app = build(args.model)
    app.queue(max_size=10)
    app.launch(server_port=args.port, share=args.share,
               theme=gr.themes.Soft(),
               css=".stats-box{font-size:18px;line-height:1.8}")
