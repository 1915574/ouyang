# 可视化ske
# ske_tsne_visualization.py
import os
import numpy as np
import torch
import matplotlib.pyplot as plt
from sklearn.manifold import TSNE
from sklearn.preprocessing import StandardScaler
from torch.utils.data import DataLoader

from ske_dataset import VolleyballDataset      # ← 已上传的数据集脚本
from ske_train import STGCN, GROUP_ACTIONS     # ← 假设 GROUP_ACTIONS 也在 ske_train.py 中

# ▶ 路径与参数 —— 按需修改
DATA_ROOT   = '/media/rose/f294ea1c-acf9-4f41-8085-a7454ce8af5a/catherine/jun/data/skeleton_data_volleyball/volleyball_skeleton_data'         # 骨架数据根目录
TEST_IDS    = [4, 5, 9, 11, 14, 20, 21, 25,
               29, 34, 35, 37, 43, 44, 45, 47] # 测试 video_id 列表
BATCH_SIZE  = 8
MODEL_PATH  = 'best_ske_model.pth'             # 训练好权重
NUM_CLASSES = len(GROUP_ACTIONS)

device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

# ▶ 数据集
test_dataset = VolleyballDataset(
    DATA_ROOT,
    TEST_IDS,

)
test_loader = DataLoader(
    test_dataset,
    batch_size=BATCH_SIZE,
    shuffle=False,
    num_workers=4,
    pin_memory=True,
    persistent_workers=True,
)

# ▶ 模型
model = STGCN(num_classes=NUM_CLASSES)
model.load_state_dict(torch.load(MODEL_PATH, map_location=device))
model.to(device).eval()

# ▶ 提取特征
all_feats, all_labels = [], []
with torch.no_grad():
    for ske, labels, vid_ids, frame_ids in test_loader:
        ske = ske.to(device)                   # (N, C, T, V, M)
        feats = model(ske, return_feature=True)
        all_feats.append(feats.cpu())
        all_labels.append(labels)

all_feats  = torch.cat(all_feats).numpy()
all_labels = torch.cat(all_labels).numpy()

# ▶ 标准化
all_feats_std = StandardScaler().fit_transform(all_feats)

# ▶ t-SNE
tsne = TSNE(
    n_components=2,
    perplexity=30,
    n_iter=1000,
    init='pca',
    learning_rate='auto',
    random_state=42
)
emb2d = tsne.fit_transform(all_feats_std)

# ▶ 可视化 —— 与 RGB 脚本保持同格式
plt.figure(figsize=(10, 8))
scatter = plt.scatter(
    emb2d[:, 0], emb2d[:, 1],
    c=all_labels,
    cmap='tab10' if NUM_CLASSES <= 10 else 'tab20',
    alpha=0.8,
    s=24,
)
handles, _ = scatter.legend_elements()
plt.legend(handles, GROUP_ACTIONS, title='Classes', loc='best', fontsize=9)

plt.grid(False)
plt.xlabel('')
plt.ylabel('')
plt.title('')

plt.tight_layout()
plt.savefig('tsne_embedding_axis_ske.png', dpi=300)
plt.show()

print('✅ 坐标轴版骨架 t-SNE 图已保存为 tsne_embedding_axis_ske.png')

