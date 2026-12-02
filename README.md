# 🍓 草莓成熟度检测 · Strawberry Ripeness Detection

[![license](https://img.shields.io/badge/license-MIT-green)](LICENSE)
[![python](https://img.shields.io/badge/python-3.10%2B-blue)](requirements.txt)
[![ultralytics](https://img.shields.io/badge/Ultralytics-YOLOv8-0bf)](https://github.com/ultralytics/ultralytics)
[![mAP50](https://img.shields.io/badge/box%20mAP50-0.802-brightgreen)](#实测指标)
[![mask](https://img.shields.io/badge/mask%20mAP50-0.795-informational)](#同一份标签第二个任务实例分割)

**给一张温室里拍的草莓照片，模型框出每一颗果，并判断它是全熟、半熟还是未熟。**

- 566 张实拍图 / 1734 个框 / 3 类，**mAP50 0.802、mAP50-95 0.701**（114 张验证集，346 个实例）
- 同一份多边形标签又训了一个实例分割模型：**mask mAP50 0.795、mAP50-95 0.648**，单张 5.2 ms
- YOLOv8n @ 640px，单张检测推理 **4.8 ms**（RTX 4060 Laptop），整轮训练 18 分钟
- 五个入口：命令行检测、命令行分割、Gradio 网页、FastAPI 接口（自带前端页面）、预标注工具；两个网页端都能切换检测 / 分割

![预测结果](docs/assets/predictions.jpg)

> 上面四张是仓库自带 `samples/` 里的图。**绿框 = 全熟、橙框 = 半熟、红框 = 未熟**，框上数字是置信度。

---

## 实测指标

114 张验证图、346 个实例，`imgsz=640`、`conf=0.001`（ultralytics 默认评测口径）：

| 类别 | 验证集实例数 | Precision | Recall | AP50 | AP50-95 |
| --- | --- | --- | --- | --- | --- |
| fullripe 全熟 | 102 | 0.928 | 0.775 | **0.885** | 0.801 |
| semiripe 半熟 | 44 | 0.752 | 0.705 | 0.717 | 0.672 |
| unripe 未熟 | 200 | 0.846 | 0.740 | 0.803 | 0.629 |
| **all** | **346** | **0.842** | **0.740** | **0.802** | **0.701** |

训练配置：`yolov8n.pt`、640px、batch 16、200 轮上限（第 167 轮最好，第 197 轮触发早停）、fliplr 0.5 / flipud 0.3 / degrees 10 / mosaic 1.0 / mixup 0.1。

![训练曲线](docs/assets/results.png)

![混淆矩阵](docs/assets/confusion_matrix.png)

半熟类最难：它和未熟之间的边界本身就有主观性（同一颗果，有人算半熟有人算未熟）。

---

## 同一份标签，第二个任务：实例分割

检测只给框，分割给每颗果的掩膜轮廓。这批标签本来就是 Roboflow 的多边形导出（见下面「数据」一节的格式说明），不用重新标注，把模型换成 `-seg` 就能直接训。

| 任务 | Precision | Recall | mAP50 | mAP50-95 | 单张推理 |
| --- | --- | --- | --- | --- | --- |
| 检测 box（YOLOv8n，200 轮） | 0.842 | 0.740 | **0.802** | **0.701** | 4.8 ms |
| 分割 box（YOLOv8n-seg，200 轮） | 0.798 | 0.749 | 0.791 | 0.684 | 5.2 ms |
| 分割 mask | 0.800 | 0.751 | 0.795 | 0.648 | 5.2 ms |

逐类 mask 指标（同一验证集，346 个实例）：

| 类别 | 实例数 | Precision | Recall | AP50 | AP50-95 |
| --- | --- | --- | --- | --- | --- |
| fullripe 全熟 | 102 | 0.937 | 0.725 | 0.846 | 0.695 |
| semiripe 半熟 | 44 | 0.631 | 0.773 | 0.721 | 0.653 |
| unripe 未熟 | 200 | 0.831 | 0.755 | 0.819 | 0.596 |
| **all** | **346** | **0.800** | **0.751** | **0.795** | **0.648** |

![检测与分割对比](docs/assets/seg-compare.jpg)

每一行三列都是同一张样例图：原图 / 检测框 / 分割掩膜；框颜色都按成熟度上色，不是按置信度。

几点如实说明：

- 分割模型的**框指标**比纯检测低一个点左右（0.791 vs 0.802）：多了一个掩膜分支分走容量，而且这次 batch 是 8（显卡同时还在跑另一个项目），检测那版是 batch 16。
- 掩膜的 mAP50 和框基本持平，但 mAP50-95 掉到 0.648——像素级 IoU 要求轮廓严丝合缝，而标注本身是多边形近似，这一项天然吃亏。
- 半熟类 mask 的 Precision 只有 0.631：它和未熟的边界本来就模糊，掩膜比框更容易把这个标注歧义暴露出来。
- 训练 200 轮上限，第 115 轮最好，第 145 轮早停，RTX 4060 Laptop 上 20 分钟。

---

## 快速开始

### 1. 装依赖

需要 Python **3.10+**（`gradio 6` 的最低要求，3.9 上 `pip` 会直接解析失败）。

```bash
git clone https://github.com/Caozheng-lab/strawberry-ripeness-detection.git
cd strawberry-ripeness-detection
pip install -r requirements.txt
```

`weights/best.pt`（6 MB）已经在仓库里，不训练也能直接推理。

### 2. 命令行推理

```bash
python predict.py samples                  # 整个目录
python predict.py 我的照片/xx.jpg --conf 0.5
python predict_seg.py samples              # 实例分割：掩膜半透明叠加 + 面积统计
```

`predict.py` 读 `weights/best.pt`、写 `runs/predict/`；`predict_seg.py` 读 `weights/best-seg.pt`、写 `runs/predict-seg/`。两个权重都在仓库里，不用训练也能跑。

### 3. Gradio 网页 Demo

```bash
python demo.py                             # 检测权重：http://127.0.0.1:7860
python demo.py --model weights/best-seg.pt # 分割权重：额外画出半透明掩膜
```

上传或拍照 → 出框和统计（全熟几个、半熟几个、未熟几个）。传分割权重时，每颗果实会先铺一层半透明掩膜再描轮廓，统计里多一行掩膜平均面积。

### 4. API + 自带前端

```bash
python server.py          # 同一个端口，页面和接口一起起
```

- `POST /api/predict?mode=detect`：默认模式，返回归一化框 + 各类计数 + 中文标签
- `POST /api/predict?mode=seg`：在框的基础上多返回 `masks`（归一化多边形 + 掩膜像素面积）和 `overlay`（画好掩膜的 JPEG data URL），前端可以直接贴图
- `GET /api/health`：健康检查（列出已加载的模型，没加载 `seg` 时前端会把分割按钮置灰）
- `GET /`：`website/index.html`（拖拽上传 / 摄像头拍摄 / 结果面板 / 成熟度分布）

页面左上角有「检测框 / 实例分割」切换：检测模式用 canvas 自己画框，分割模式显示服务端渲染的掩膜叠加图；摄像头实时模式切到分割后，前端按返回的多边形逐帧填充掩膜。

### 5. 训练 / 评测

```bash
python train.py                                   # 默认 100 轮
python train.py --model yolov8s.pt --epochs 200 --name v2
python train_seg.py --epochs 200                  # 实例分割，默认 yolov8n-seg

# 复现上面的指标
yolo val model=weights/best.pt data=datasets/data.yaml imgsz=640
yolo val model=weights/best-seg.pt data=datasets/data.yaml imgsz=640
```

`runs/train/<name>/` 下有 `weights/best.pt`、`results.csv` 和全套曲线图；分割训练写到 `runs/train-seg/<name>/`，`results.csv` 里同时有 `metrics/mAP50(B)` 和 `metrics/mAP50(M)` 两套指标。

### 6. 用你自己的照片继续加数据

```bash
# 照片放进 new_photos/
python label_new.py            # 模型自动预标注
python label_new.py --review   # 生成 annotated_*.jpg 人工检查
python label_new.py --merge    # 并进 datasets/train
python train.py --epochs 100 --name v3
```

---

## 一个踩到的坑：类别顺序是反的

原项目的 `data.yaml` 写的是 `0: unripe / 1: semiripe / 2: fullripe`，但把训练集标签画到图上就会发现：**id 0 的框全是红透的果、id 2 的框全是白或绿的果**——顺序整个反了。数据集是 Roboflow 按字母序导出的（`ripe` / `semi-ripe` / `unripe`），手写配置时照着中文顺序填就成了 0/1/2 倒置。

后果是模型指标一切正常、Demo 显示全错：红透的草莓被标成「未熟 96%」。

修法很小：

- `datasets/data.yaml` 的 `names` 改成 `0: fullripe / 1: semiripe / 2: unripe`
- `maturity.py` 在加载模型后覆盖权重里内嵌的 `names`（旧权重的 names 是错的），三个入口共用这一份定义
- 框坐标、类别 id、权重数值一个没动，所以指标完全不变

顺手修的两处：前端图例把「绿框=全熟（置信度≥70%）」这种按置信度上色的错误说法改成按成熟度上色；`server.py`/`label_new.py` 里写死的 `D:\程序\...` 绝对路径全部换成相对路径。

---

## 数据

来源：[Kaggle · Multi-Class Strawberry Ripeness Detection](https://www.kaggle.com/datasets/mekatronik/multi-class-strawberry-ripeness-detection)（MEKATRONIK 温室实拍）。

| 项目 | 值 |
| --- | --- |
| 图片 | 566 张（train 452 / val 114） |
| 标注框 | 1734 个（fullripe 520 / semiripe 247 / unripe 967） |
| 类别 | 3 类成熟度 |
| 体积 | 约 40 MB，随仓库提供，clone 下来即可训练 |

**标签格式说明**：`datasets/*/labels/*.txt` 保留的是 Roboflow 导出的**多边形**标注（每行 `class + x1 y1 x2 y2 ...`，列数是 2n+1 而不是检测任务的 5 列）。训练和评测时 ultralytics 会自动把多边形转成外接矩形框，所以本文所有指标都是**检测口径**；权重、框坐标、类别 id 都没有因为格式变化而改动。如果你用非 ultralytics 的工具读这批标签，需要按 `seg` 格式解析。

`datasets/data.yaml` 里没有写 `path` 字段，ultralytics 会把 yaml 所在目录当数据集根目录，所以仓库放在哪个盘、哪个目录下都能跑。

图片版权归数据集原作者，这里仅用于演示与复现；商用请自行确认授权。

---

## 项目结构

```
.
├── train.py            训练（YOLOv8 检测）
├── train_seg.py        训练（YOLOv8 实例分割，同一份数据）
├── predict.py          命令行推理，结果图写到 runs/predict/
├── predict_seg.py      命令行分割推理，掩膜叠加图写到 runs/predict-seg/
├── demo.py             Gradio 网页 Demo
├── server.py           FastAPI（同时托管 website/ 前端）
├── label_new.py        预标注 → 人工改 → 并进训练集
├── maturity.py         类别名与配色（唯一来源）
├── weights/best.pt     检测权重，6 MB
├── weights/best-seg.pt 分割权重，6.8 MB
├── datasets/           566 张图 + YOLO 多边形标签 + data.yaml
├── samples/            4 张演示图
├── website/index.html  前端页面（拖拽 / 摄像头 / 结果面板）
├── tools/              出图脚本（README 里的对比图都由它生成）
└── docs/assets/        预测图、检测/分割对比图、训练曲线、混淆矩阵、PR 曲线
```

实测输出（`python predict.py samples`）：

```text
sample_01.jpg                            fullripe=6  unripe=3
sample_02.jpg                            fullripe=2  semiripe=1  unripe=3
sample_03.jpg                            fullripe=1  unripe=1
sample_04.jpg                            unripe=7

合计 4 张图，检测到 24 个果实
  fullripe  9
  semiripe  1
  unripe    14
结果图已写入: .../runs/predict
```

实例分割（`python predict_seg.py samples`）：

```text
sample_01.jpg                            fullripe=6                         掩膜面积 4683 px
sample_02.jpg                            fullripe=3  unripe=3               掩膜面积 3815 px
sample_03.jpg                            fullripe=1  unripe=5               掩膜面积 72798 px
sample_04.jpg                            unripe=5                           掩膜面积 2092 px

合计 4 张图，分割出 23 个果实
  fullripe  10
  semiripe  0
  unripe    13
平均掩膜面积: 3625 px（掩膜像素总和 83389）
```

---

## 局限

- 只验证过温室草莓这一种作物、这一种拍摄条件（白色种植槽 + 晴天顺光）；换场景需要重新标数据。
- 白色的育果袋、反光的塑料膜会被误判成「未熟」——`samples/sample_04.jpg` 那张就能看到一批高置信度的误检。模型学到的是「白/绿外观 ≈ 未熟」，并不真的判断那是不是一颗果。这是这份数据集最值得补的短板。
- 模型是 yolov8n，速度优先。换 `yolov8s/m` 通常还能涨 2~4 个点，但推理会慢一倍以上。
- 密集遮挡、强反光、离镜头很远的果会漏检；`conf` 调低能捞回来一些，代价是误检变多。
- 半熟 / 未熟的边界有标注噪声，这部分指标已经接近标注一致性上限。
- 分割的掩膜轮廓直接来自标注多边形（11~273 个点），边缘是折线近似，不会比标注更贴合真实果形；需要更细的边缘得自己重标。

## License

MIT © 2026 [Caozheng-lab](https://github.com/Caozheng-lab)
