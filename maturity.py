"""类别定义与配色（类别 id 的视觉语义以本文件为准）。

数据集的类别 id 是 Roboflow 按字母序导出的：ripe / semi-ripe / unripe，
即 id 0 = 红透的果、id 1 = 半红半白、id 2 = 白/绿的果。
部分旧权重文件里内嵌的 names 顺序是反的，所以三个脚本加载模型后都会调用
`apply_names()` 覆盖一遍，避免把「全熟」显示成「未熟」。
"""

NAMES = {0: "fullripe", 1: "semiripe", 2: "unripe"}
NAMES_CN = {0: "全熟", 1: "半熟", 2: "未熟"}
# OpenCV 用 BGR：(蓝, 绿, 红)
COLORS = {0: (60, 180, 60), 1: (0, 165, 255), 2: (60, 60, 220)}
DEFAULT_COLOR = (255, 255, 0)


def apply_names(model):
    """把类别名修正到模型的输出上，返回 model 本身。"""
    model.model.names = dict(NAMES)   # YOLO.names 是只读属性，只能改底下的 model
    return model


def color_of(class_id: int):
    return COLORS.get(int(class_id), DEFAULT_COLOR)


def label_of(class_id: int) -> str:
    return "%s %s" % (NAMES.get(int(class_id), "?"), NAMES_CN.get(int(class_id), ""))
