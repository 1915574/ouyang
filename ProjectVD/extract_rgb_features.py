import os
import numpy as np
import torch
from torch.utils.data import DataLoader
from torchvision import transforms

from rgb_dataset import VolleyballDataset
from rgb_train import GroupActivityModel

# ==== 配置部分 ====
DATA_ROOT = '/media/rose/f294ea1c-acf9-4f41-8085-a7454ce8af5a/catherine/jun/volleyball'
MODEL_PATH = 'best_rgb_model.pth'
SAVE_TRAIN = 'rgb_features_train.npy'
SAVE_TEST = 'rgb_features_test.npy'
TRAIN_BATCH_SIZE = 32
TEST_BATCH_SIZE = 8
DEVICE = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

# ==== 视频 ID ====
train_ids = [1, 3, 6, 7, 10, 13, 15, 16, 18, 22, 23, 31, 32, 36, 38, 39, 40, 41, 42, 48, 50, 52, 53, 54,
             0, 2, 8, 12, 17, 19, 24, 26, 27, 28, 30, 33, 46, 49, 51]
test_ids = [4, 5, 9, 11, 14, 20, 21, 25, 29, 34, 35, 37, 43, 44, 45, 47]

# ==== 图像预处理 ====
transform = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.ToTensor(),
    transforms.Normalize(mean=[0.485, 0.456, 0.406],
                         std=[0.229, 0.224, 0.225]),
])

# ==== 加载模型 ====
model = GroupActivityModel(num_classes=8).to(DEVICE)
model.load_state_dict(torch.load(MODEL_PATH))
model.eval()

# ==== 特征提取函数 ====
def extract_features(video_ids, save_path, split_name,batch_size):
    dataset = VolleyballDataset(DATA_ROOT, video_ids, transform=transform, use_augment=False)
    loader = DataLoader(dataset, batch_size=batch_size, shuffle=False, num_workers=4)

    features = []

    with torch.no_grad():
        for images, boxes, actions, labels, video_ids, frame_ids in loader:
            images = images.to(DEVICE)
            boxes = boxes.to(DEVICE)

            feats = model(images, boxes, return_feature=True)  # shape: [B, 512]

            for i in range(feats.size(0)):
                features.append({
                    'video_id': int(video_ids[i]),
                    'frame_id': int(frame_ids[i]),
                    'label': int(labels[i]),
                    'feature': feats[i].cpu().numpy()
                })

    np.save(save_path, features)
    print(f"[{split_name}] Saved {len(features)} features to {save_path}")

# ==== 主程序 ====
if __name__ == '__main__':
    extract_features(train_ids, SAVE_TRAIN, split_name="Train", batch_size=TRAIN_BATCH_SIZE)
    extract_features(test_ids, SAVE_TEST, split_name="Test", batch_size=TEST_BATCH_SIZE)
