# ======采样数据======
import pandas as pd

SEED = 42

# 读取原始数据，可以改成其它的数据集
df = pd.read_csv('datasets/ddr/DR_grading.csv')

# 分别采样0级和1级各2500张
df_0 = df[df['diagnosis'] == 0].sample(n=2500, random_state=SEED)
df_1 = df[df['diagnosis'] == 1].sample(n=2500, random_state=SEED)

# 合并并保存
df_sampled = pd.concat([df_0, df_1], ignore_index=True)
df_sampled = df_sampled.sample(frac=1, random_state=42).reset_index(drop=True)  # 打乱顺序

df_sampled.to_csv('datasets/ddr/DR_grading_sampled.csv', index=False)

print(f"采样完成！共采样 {len(df_sampled)} 条数据")
print(f"0级: {len(df_0)} 条")
print(f"1级: {len(df_1)} 条")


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