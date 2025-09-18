# 数据增强+VGG16+ROI+Embed+Softmax 8399 8529 52
import os
import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader
from torchvision.models import vgg16, VGG16_Weights
from torchvision import transforms
from rgb_dataset import VolleyballDataset
from plot_metrics import plot_loss_acc, plot_confusion_matrix
from sklearn.metrics import confusion_matrix
import random
from torchvision.ops import roi_align
import time
import torch.nn.functional as F

torch.cuda.empty_cache()
NUM_EPOCHS = 60
GROUP_ACTIONS = ['r_set', 'r_spike', 'r_pass', 'r_winpoint', 'l_set', 'l_spike', 'l_pass', 'l_winpoint']
device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')


def seed_everything(seed=42):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


class VGG16Backbone(nn.Module):
    def __init__(self):
        super(VGG16Backbone, self).__init__()
        vgg = vgg16(weights=VGG16_Weights.IMAGENET1K_V1)
        self.features = vgg.features[:30]  # 到conv5_3层
        # 输出通道数为512

    def forward(self, x):
        return self.features(x)  # [B, 512, 14, 14]


class GroupActivityModel(nn.Module):
    def __init__(self, num_classes=8):
        super(GroupActivityModel, self).__init__()
        self.backbone = VGG16Backbone()
        feature_dim = 512 * 5 * 5

        self.embedding = nn.Sequential(
            nn.Linear(feature_dim, 1024),
            nn.ReLU(inplace=True),
            nn.Dropout(0.5),
            nn.Linear(1024, 256),
            nn.ReLU(inplace=True),
            nn.Dropout(0.3)
        )
        self.classifier = nn.Linear(256, num_classes)

    def forward(self, images, boxes, return_feature=False):
        B, _, H, W = images.shape
        features = self.backbone(images)

        spatial_scale = 1.0 / 16  # VGG16 下采样率为16
        boxes_flat = boxes.view(-1, 4)
        batch_idx = torch.arange(
            B, device=boxes.device
        ).unsqueeze(1).repeat(1, boxes.shape[1]).view(-1).float().unsqueeze(1)

        x1 = boxes_flat[:, 0]
        y1 = boxes_flat[:, 1]
        x2 = x1 + boxes_flat[:, 2]
        y2 = y1 + boxes_flat[:, 3]
        rois = torch.cat([batch_idx, x1.unsqueeze(1), y1.unsqueeze(1),
                          x2.unsqueeze(1), y2.unsqueeze(1)], dim=1)

        roi_feats = roi_align(
            features,
            rois,
            output_size=(5, 5),
            spatial_scale=spatial_scale,
            aligned=True
        )

        roi_feats = roi_feats.view(B * boxes.shape[1], -1)
        embeds = self.embedding(roi_feats)
        embeds = embeds.view(B, boxes.shape[1], -1)
        group_feat = embeds.mean(dim=1)
        if return_feature:
            return group_feat
        out = self.classifier(group_feat)
        return out


class LabelSmoothingCrossEntropy(nn.Module):
    def __init__(self, epsilon=0.1, reduction='mean'):
        super().__init__()
        self.epsilon = epsilon
        self.reduction = reduction

    def forward(self, preds, target):
        num_classes = preds.size(-1)
        log_probs = F.log_softmax(preds, dim=-1)
        target_onehot = F.one_hot(target, num_classes).float()
        smoothed_target = (1 - self.epsilon) * target_onehot + self.epsilon / num_classes
        loss = (-smoothed_target * log_probs).sum(dim=-1)
        if self.reduction == 'mean':
            return loss.mean()
        elif self.reduction == 'sum':
            return loss.sum()
        else:
            return loss


def evaluate(model, loader, criterion):
    model.eval()
    running_loss, correct, total = 0, 0, 0
    preds_all, labels_all = [], []

    with torch.no_grad():
        for images, boxes, actions, labels, video_ids, frame_ids in loader:
            images, boxes, labels = images.to(device), boxes.to(device), labels.to(device)
            outputs = model(images, boxes)
            loss = criterion(outputs, labels)
            running_loss += loss.item()
            _, preds = outputs.max(1)
            correct += preds.eq(labels).sum().item()
            total += labels.size(0)
            preds_all.append(preds.cpu())
            labels_all.append(labels.cpu())

    avg_loss = running_loss / len(loader)
    acc = correct / total
    preds_all = torch.cat(preds_all)
    labels_all = torch.cat(labels_all)
    conf_mat = confusion_matrix(labels_all, preds_all)
    return avg_loss, acc, conf_mat


if __name__ == "__main__":
    seed_everything(42)
    g = torch.Generator()
    g.manual_seed(42)
    def worker_init_fn(worker_id):
        np.random.seed(42 + worker_id)
        random.seed(42 + worker_id)

    train_ids = [1, 3, 6, 7, 10, 13, 15, 16, 18, 22, 23, 31, 32, 36, 38, 39, 40, 41, 42, 48, 50, 52, 53, 54,
                 0, 2, 8, 12, 17, 19, 24, 26, 27, 28, 30, 33, 46, 49, 51]
    test_ids = [4, 5, 9, 11, 14, 20, 21, 25, 29, 34, 35, 37, 43, 44, 45, 47]

    transform = transforms.Compose([
        transforms.Resize((224, 224)),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406],
                             std=[0.229, 0.224, 0.225]),
    ])

    train_dataset = VolleyballDataset('/media/rose/f294ea1c-acf9-4f41-8085-a7454ce8af5a/catherine/jun/volleyball',
                                      train_ids, transform=transform, use_augment=True)
    test_dataset = VolleyballDataset('/media/rose/f294ea1c-acf9-4f41-8085-a7454ce8af5a/catherine/jun/volleyball',
                                     test_ids, transform=transform, use_augment=False)
    print(len(train_dataset), len(test_dataset))

    train_loader = DataLoader(train_dataset, batch_size=32, shuffle=True, num_workers=4, pin_memory=True,
                              persistent_workers=True, worker_init_fn=worker_init_fn, generator=g)
    test_loader = DataLoader(test_dataset, batch_size=8, shuffle=False, num_workers=4, pin_memory=True,
                             persistent_workers=True, worker_init_fn=worker_init_fn, generator=g)

    model = GroupActivityModel(num_classes=8).to(device)
    criterion = LabelSmoothingCrossEntropy(epsilon=0.1).to(device)
    optimizer = optim.AdamW(model.parameters(), lr=1e-4, weight_decay=3e-4)

    steps_per_epoch = len(train_loader)
    scheduler = torch.optim.lr_scheduler.OneCycleLR(
        optimizer,
        max_lr=8e-4,
        steps_per_epoch=steps_per_epoch,
        epochs=NUM_EPOCHS,
        pct_start=0.3,
        anneal_strategy='cos',
        div_factor=10.0,
        final_div_factor=1e4
    )

    best_acc = 0
    best_conf_mat = None
    best_epoch = 0
    history = {
        'train_loss': [],
        'val_loss': [],
        'train_acc': [],
        'val_acc': []
    }

    for epoch in range(NUM_EPOCHS):
        start_time = time.time()
        model.train()
        running_loss, correct, total = 0, 0, 0

        for images, boxes, actions, labels, video_ids, frame_ids in train_loader:
            images, boxes, labels = images.to(device), boxes.to(device), labels.to(device)
            optimizer.zero_grad()
            outputs = model(images, boxes)
            loss = criterion(outputs, labels)
            loss.backward()
            optimizer.step()
            scheduler.step()
            running_loss += loss.item()
            _, preds = outputs.max(1)
            correct += preds.eq(labels).sum().item()
            total += labels.size(0)

        train_loss = running_loss / len(train_loader)
        train_acc = correct / total
        history['train_loss'].append(train_loss)
        history['train_acc'].append(train_acc)

        val_loss, val_acc, conf_mat = evaluate(model, test_loader, criterion)
        history['val_loss'].append(val_loss)
        history['val_acc'].append(val_acc)
        epoch_time = time.time() - start_time

        if val_acc > best_acc:
            best_acc = val_acc
            best_epoch = epoch + 1
            best_conf_mat = conf_mat
            torch.save(model.state_dict(), 'best_rgb_ablation.pth')
            print(f" New best at epoch {best_epoch}!")

        print(
            f"Epoch {epoch + 1} | Time: {epoch_time:.1f}s | "
            f"Train Loss {train_loss:.4f} | Train Acc {train_acc:.4f} | "
            f"Val Loss {val_loss:.4f} | Val Acc {val_acc:.4f} | "
            f"Best Acc: {best_acc:.4f} (epoch {best_epoch})"
        )

    save_path = '/media/rose/f294ea1c-acf9-4f41-8085-a7454ce8af5a/catherine/ouyang/ProjectVD/rgb_metrics'
    plot_loss_acc(history, NUM_EPOCHS, save_path)
    plot_confusion_matrix(best_conf_mat, save_path)

    per_class_acc = best_conf_mat.diagonal() / best_conf_mat.sum(axis=1)
    mpca = np.nanmean(per_class_acc)
    print(f"\nBest Model MPCA: {mpca:.4f}")
