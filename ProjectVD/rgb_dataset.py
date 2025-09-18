import os
import torch
from torch.utils.data import Dataset
from PIL import Image
from torch.utils.data import get_worker_info
from rgb_custom_augment import CustomAugment

# 共9种个体动作
individual_action_dict = {
    'blocking': 0,
    'digging': 1,
    'falling': 2,
    'jumping': 3,
    'moving': 4,
    'setting': 5,
    'spiking': 6,
    'standing': 7,
    'waiting': 8,
}

group_action_dict = {
    'r_set': 0, 'r_spike': 1, 'r-pass': 2, 'r_winpoint': 3,
    'l_set': 4, 'l-spike': 5, 'l-pass': 6, 'l_winpoint': 7,
}


class VolleyballDataset(Dataset):
    def __init__(self, root, video_ids, transform=None, use_augment=False):
        self.root = root
        self.transform = transform
        self.high_res_ids = {2, 37, 38, 39, 40, 41, 44, 45}
        self.samples = []

        # 多进程安全的增强初始化
        if use_augment:
            worker_info = get_worker_info()
            seed = 42 + worker_info.id if worker_info else 42
            self.augment = CustomAugment(seed=seed)
        else:
            self.augment = None

        # 初始化数据集（保持原有逻辑）
        for vid in video_ids:
            ann_path = os.path.join(root, f"{vid}", 'annotations.txt')
            if not os.path.exists(ann_path):
                continue

            with open(ann_path, 'r') as f:
                lines = f.readlines()

            for line_idx, line in enumerate(lines):
                parts = line.strip().split()
                if len(parts) < 2:
                    continue

                img_name = parts[0].replace('.jpg', '')
                group_label = parts[1]

                if group_label not in group_action_dict:
                    continue

                players = []
                actions = []
                for i in range(2, len(parts), 5):
                    if i + 4 >= len(parts):
                        break
                    try:
                        x, y, w, h, action = parts[i:i + 5]
                        box = [int(x), int(y), int(w), int(h)]
                        if action not in individual_action_dict:
                            players = []
                            break
                        action_id = individual_action_dict[action]
                        players.append(box)
                        actions.append(action_id)
                    except:
                        players = []
                        break

                if len(players) == 0:
                    continue

                while len(players) < 12:
                    players.extend(players[:(12 - len(players))])
                    actions.extend(actions[:(12 - len(actions))])

                players = players[:12]
                actions = actions[:12]

                img_path = os.path.join(root, f"{vid}", f"{img_name}", f"{img_name}.jpg")
                if not os.path.exists(img_path):
                    continue

                sample = {
                    'img_path': img_path,
                    'boxes': players,
                    'actions': actions,
                    'group_label': group_action_dict[group_label],
                }
                self.samples.append(sample)

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, idx):
        sample = self.samples[idx]
        img = Image.open(sample['img_path']).convert('RGB')
        boxes = torch.tensor(sample['boxes'], dtype=torch.float32)
        orig_boxes = boxes.clone()

        if self.augment:
            img, boxes = self.augment(img, boxes)
            orig_w, orig_h = img.size
        else:
            video_id = int(os.path.basename(os.path.dirname(os.path.dirname(sample['img_path']))))
            orig_w, orig_h = (1920, 1080) if video_id in self.high_res_ids else (1280, 720)

        scale_x = 224.0 / orig_w
        scale_y = 224.0 / orig_h
        boxes[:, 0] *= scale_x
        boxes[:, 1] *= scale_y
        boxes[:, 2] *= scale_x
        boxes[:, 3] *= scale_y

        if self.transform:
            img = self.transform(img)

        actions = torch.tensor(sample['actions'], dtype=torch.long)
        group_label = torch.tensor(sample['group_label'], dtype=torch.long)
        video_id = int(os.path.basename(os.path.dirname(os.path.dirname(sample['img_path']))))
        frame_id = int(os.path.basename(os.path.dirname(sample['img_path'])))
        return img, boxes, actions, group_label, video_id, frame_id