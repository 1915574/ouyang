#ske_dataset.py
import os
import json
import numpy as np
import torch
from torch.utils.data import Dataset

class VolleyballDataset(Dataset):
    def __init__(self, root_dir, video_ids):
        self.root_dir = root_dir
        self.video_ids = video_ids
        self.samples = []

        for video_id in self.video_ids:
            video_path = os.path.join(self.root_dir, str(video_id))
            if not os.path.exists(video_path):
                continue

            for frame_dir in os.listdir(video_path):
                frame_path = os.path.join(video_path, frame_dir)
                if os.path.isdir(frame_path):
                    json_files = sorted(
                        [f for f in os.listdir(frame_path) if f.endswith('.json')],
                        key=lambda x: int(x.split('.')[0])
                    )
                    if len(json_files) == 10:
                        with open(os.path.join(frame_path, json_files[5]), 'r') as f:
                            activity = json.load(f)['activities']
                        self.samples.append((frame_path, json_files, activity))

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, idx):
        frame_path, json_files, activity = self.samples[idx]
        input_data = np.zeros((10, 12, 18, 3), dtype=np.float32)

        for t, json_file in enumerate(json_files):
            with open(os.path.join(frame_path, json_file), 'r') as f:
                keypoints = np.array(json.load(f)['keypoints'], dtype=np.float32)
                if keypoints.ndim == 4:
                    keypoints = keypoints.squeeze(1)
                input_data[t] = keypoints[:12]

        input_tensor = torch.from_numpy(input_data).permute(3, 0, 2, 1).float()
        video_id = int(os.path.basename(os.path.dirname(frame_path)))
        frame_id = int(os.path.basename(frame_path))  # 子文件夹名就是中心帧ID
        return input_tensor, torch.tensor(activity, dtype=torch.long), video_id, frame_id