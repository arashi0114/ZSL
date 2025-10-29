# ======采样数据======
# 见data/sample_data.py

# ======分割======
from Segmentation.seg_unet import segment, UnetModel
input_folder = "path/to/input_images"
output_folder = "path/to/output_images"
csv_file = "path/to/data.csv"

# 加载三个模型，分别对应三个病理特征
model1 = UnetModel(
    model_path="path/to/model1_weights.pth",
)

model2 = UnetModel(
    model_path="path/to/model2_weights.pth",
)

model3 = UnetModel(
    model_path="path/to/model3_weights.pth",
)

# 执行推理
segment(input_folder, output_folder, model1, model2, model3, csv_file)

# ======聚类======