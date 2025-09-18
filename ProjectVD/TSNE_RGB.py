# RGB的TSNE可视化
import os
import numpy as np
import torch
import matplotlib.pyplot as plt
from sklearn.manifold import TSNE
from sklearn.preprocessing import StandardScaler

from rgb_dataset import VolleyballDataset
from rgb_train import GroupActivityModel, GROUP_ACTIONS
from torchvision import transforms

device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

# 测试集配置
test_ids = [4, 5, 9, 11, 14, 20, 21, 25, 29, 34, 35, 37, 43, 44, 45, 47]
transform = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.ToTensor(),
    transforms.Normalize(mean=[0.485, 0.456, 0.406],
                         std=[0.229, 0.224, 0.225]),
])

test_dataset = VolleyballDataset(
    '/media/rose/f294ea1c-acf9-4f41-8085-a7454ce8af5a/catherine/jun/volleyball',
    test_ids,
    transform=transform,
    use_augment=False,
)
test_loader = torch.utils.data.DataLoader(
    test_dataset, batch_size=8, shuffle=False,
    num_workers=4, pin_memory=True, persistent_workers=True,
)

# 模型加载
model = GroupActivityModel(num_classes=8)
model.load_state_dict(torch.load('best_rgb_model.pth', map_location=device))
model.to(device).eval()

# 提取特征
all_feats, all_labels = [], []
with torch.no_grad():
    for imgs, boxes, actions, labels, vid_ids, frame_ids in test_loader:
        imgs, boxes = imgs.to(device), boxes.to(device)
        feats = model(imgs, boxes, return_feature=True)
        all_feats.append(feats.cpu())
        all_labels.append(labels)

all_feats  = torch.cat(all_feats).numpy()
all_labels = torch.cat(all_labels).numpy()

# 标准化
all_feats_std = StandardScaler().fit_transform(all_feats)

# t-SNE 降维
tsne = TSNE(n_components=2, perplexity=30, n_iter=1000, init='pca', learning_rate='auto', random_state=42)
emb2d = tsne.fit_transform(all_feats_std)

# 可视化（保留坐标轴，无网格，无标题）
plt.figure(figsize=(10, 8))
scatter = plt.scatter(
    emb2d[:, 0], emb2d[:, 1],
    c=all_labels,
    cmap='tab10' if len(GROUP_ACTIONS) <= 10 else 'tab20',
    alpha=0.8,
    s=24,
)

# 图例
handles, _ = scatter.legend_elements()
plt.legend(handles, GROUP_ACTIONS, title='Classes', loc='best', fontsize=9)

# ✅ 保留坐标轴刻度、边框，❌ 取消网格和标题
plt.grid(False)
plt.xlabel('')      # 可写成 'Dim 1' 或留空 ''
plt.ylabel('')
plt.title('')        # 不显示标题

plt.tight_layout()
plt.savefig('tsne_embedding_axis.png', dpi=300)
plt.show()

print('✅ 坐标轴版 t-SNE 图已保存为 tsne_embedding_axis.png')
