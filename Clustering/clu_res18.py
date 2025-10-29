import os
import sys
import torch
from torch import nn
from torchvision import models, transforms
from torch.utils.data import Dataset, DataLoader
from tqdm import tqdm
import numpy as np
import pandas as pd
from PIL import Image
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import (
    accuracy_score, confusion_matrix,
    adjusted_rand_score, silhouette_score,
    classification_report
)
from sklearn.cluster import AgglomerativeClustering

# 导入项目工具函数
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from utils.utils import cvtColor, seed_everything

# 1. 加载图像并提取特征
class ImageDataset(Dataset):
    def __init__(self, img_paths, transform=None):
        self.img_paths = img_paths
        self.transform = transform

    def __len__(self):
        return len(self.img_paths)

    def __getitem__(self, idx):
        img_path = self.img_paths[idx]
        try:
            img = Image.open(img_path)
            img = cvtColor(img)  # 使用utils中的cvtColor统一转换为RGB
            if self.transform:
                img = self.transform(img)
            return img
        except Exception as e:
            print(f"Error loading image {img_path}: {e}")
            return None

# 使用预训练的ResNet18模型提取特征
def extract_features(img_paths, device):
    # 使用新的weights参数代替已弃用的pretrained
    weights = models.ResNet18_Weights.DEFAULT
    model = models.resnet18(weights=weights)
    model.eval()  # 切换到评估模式
    model = model.to(device)  # 将模型移到GPU

    # 定义图像预处理转换
    transform = transforms.Compose([
        transforms.Resize((224, 224)),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
    ])

    # 创建数据集和数据加载器
    dataset = ImageDataset(img_paths, transform=transform)
    dataloader = DataLoader(dataset, batch_size=32, shuffle=False)

    features = []
    with torch.no_grad():
        for imgs in tqdm(dataloader, desc="Extracting Features", unit="batch"):
            # 排除读取失败的图像
            imgs = [img for img in imgs if img is not None]
            if len(imgs) == 0:
                continue

            imgs = torch.stack(imgs).to(device)  # 将图像数据移动到CUDA设备
            feature = model(imgs)
            feature = feature.cpu().numpy()  # 将特征移回CPU并转换为numpy数组
            features.append(feature)

    if len(features) == 0:
        print("No features extracted!")
    else:
        print(f"Extracted {len(features)} batches of features.")
    
    return np.vstack(features) if features else None

# 2. 读取标签文件
def load_labels(label_file, img_paths):
    df = pd.read_csv(label_file)
    file_names = [os.path.basename(path) for path in img_paths]
    labels = df[df['file_name'].isin(file_names)]['dr_grade'].apply(lambda x: 0 if x == 0 else 1).values
    return labels

# 3. 设置随机种子确保可复现性
seed_everything(seed=42)

# 4. 获取图像路径列表
img_dir = 'datasets/ddr/images_segmented'  # 分割后的图像文件夹路径
if not os.path.exists(img_dir):
    raise FileNotFoundError(f"图像目录不存在: {img_dir}")

img_paths = [os.path.join(img_dir, fname) for fname in os.listdir(img_dir) if fname.endswith('.jpg')]
if len(img_paths) == 0:
    raise ValueError(f"在 {img_dir} 中未找到任何.jpg图像")

print(f"找到 {len(img_paths)} 张图像")

# 5. 标签文件路径
label_file = 'datasets/ddr/DR_grading_sampled.csv'
if not os.path.exists(label_file):
    raise FileNotFoundError(f"标签文件不存在: {label_file}")

# 6. 获取图像特征
device = torch.device('cuda:0' if torch.cuda.is_available() else 'cpu')
print(f"使用设备: {device}")
features = extract_features(img_paths, device)

# 如果特征提取失败，退出程序
if features is None:
    print("Feature extraction failed, exiting.")
    exit(1)

# 5. 处理NaN值
if np.any(np.isnan(features)):
    print("NaN values found in features. Replacing with 0.")
    features = np.nan_to_num(features)  # 将NaN值替换为0

# 6. 标准化特征
scaler = StandardScaler()
features = scaler.fit_transform(features)

# 7. 应用Agglomerative聚类
model = AgglomerativeClustering(n_clusters=2, linkage='ward')
labels_pred = model.fit_predict(features)

# 8. 获取真实标签
labels_true = load_labels(label_file, img_paths)

# 9. 评估聚类效果
# 9.1 标签对齐 + 准确率 + 混淆矩阵
acc_direct = accuracy_score(labels_true, labels_pred)
acc_flipped = accuracy_score(labels_true, 1 - labels_pred)
best_acc = max(acc_direct, acc_flipped)
aligned_labels = labels_pred if acc_direct > acc_flipped else 1 - labels_pred

print(f"\n===== 聚类评估结果 =====")
print(f"对齐后准确率: {best_acc:.4f}")
cm = confusion_matrix(labels_true, aligned_labels)
print(f"混淆矩阵:\n{cm}")

# 9.2 ARI (不受标签排列影响)
ari = adjusted_rand_score(labels_true, labels_pred)
print(f"ARI: {ari:.4f}")

# 9.3 轮廓系数 (聚类质量)
silhouette = silhouette_score(features, labels_pred)
print(f"轮廓系数: {silhouette:.4f}")

# 9.4 详细分类报告
print(f"\n分类报告:")
print(classification_report(labels_true, aligned_labels, target_names=['健康', '病变']))

# 10. 保存评估指标到CSV
tn, fp, fn, tp = cm.ravel()
results_metrics = pd.DataFrame({
    'Accuracy': [best_acc],
    'ARI': [ari],
    'Silhouette': [silhouette],
    'TN': [tn],
    'FP': [fp],
    'FN': [fn],
    'TP': [tp],
    'Precision_0': [tn / (tn + fn) if (tn + fn) > 0 else 0],
    'Recall_0': [tn / (tn + fp) if (tn + fp) > 0 else 0],
    'Precision_1': [tp / (tp + fp) if (tp + fp) > 0 else 0],
    'Recall_1': [tp / (tp + fn) if (tp + fn) > 0 else 0],
})

# 确保输出目录存在
os.makedirs('Clustering/results', exist_ok=True)

# 保存评估指标
metrics_file = 'Clustering/results/external_validation_ddr.csv'
results_metrics.to_csv(metrics_file, index=False)
print(f"\n评估指标已保存到: {metrics_file}")

# 11. 保存聚类详细结果（每张图像的信息）
results_detail = pd.DataFrame({
    'image_path': img_paths,
    'image_name': [os.path.basename(p) for p in img_paths],
    'true_label': labels_true,
    'cluster_label': labels_pred,
    'aligned_label': aligned_labels
})
detail_file = 'Clustering/results/clustering_details.csv'
results_detail.to_csv(detail_file, index=False)
print(f"聚类详细结果已保存到: {detail_file}")

# 12. 保存特征向量和标签（用于可视化）
features_file = 'Clustering/results/features_and_labels.npz'
np.savez(features_file,
         features=features,
         labels_true=labels_true,
         labels_pred=labels_pred,
         aligned_labels=aligned_labels,
         img_paths=np.array(img_paths))
print(f"特征向量已保存到: {features_file}")
print(f"\n所有结果已保存完成！")
