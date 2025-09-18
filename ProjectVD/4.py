# 数据增强+VGG16+FPN+CBAM+ROI+Embed+Softmax 8856 8932 52
import os
import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader
from torchvision.models import vgg16,VGG16_Weights
from torchvision import transforms
from rgb_dataset import VolleyballDataset
from plot_metrics import plot_loss_acc, plot_confusion_matrix
from sklearn.metrics import confusion_matrix
import random
from torchvision.models._utils import IntermediateLayerGetter
from torchvision.ops.feature_pyramid_network import FeaturePyramidNetwork
from torchvision.ops import roi_align
import time
import torch.nn.functional as F

torch.cuda.empty_cache()
NUM_EPOCHS = 60
GROUP_ACTIONS = ['r_set',  'r_spike', 'r_pass','r_winpoint', 'l_set', 'l_spike','l_pass',  'l_winpoint']
device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

def seed_everything(seed=42):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False

class CBAM(nn.Module):
    def __init__(self, channels, reduction_ratio=8):
        super(CBAM, self).__init__()
        # 通道注意力
        self.channel_attention = nn.Sequential(
            nn.AdaptiveAvgPool2d(1),
            nn.Conv2d(channels, channels // reduction_ratio, kernel_size=1),
            nn.ReLU(inplace=True),
            nn.Conv2d(channels // reduction_ratio, channels, kernel_size=1),
            nn.Sigmoid()
        )
        # 空间注意力
        self.spatial_attention = nn.Sequential(
            nn.Conv2d(2, 1, kernel_size=7, padding=3),
            nn.Sigmoid()
        )

    def forward(self, x):
        # 通道注意力
        channel_att = self.channel_attention(x)
        x_out = x * channel_att
        # 空间注意力
        spatial_avg = torch.mean(x_out, dim=1, keepdim=True)
        spatial_max, _ = torch.max(x_out, dim=1, keepdim=True)
        spatial_att = torch.cat([spatial_avg, spatial_max], dim=1)
        spatial_att = self.spatial_attention(spatial_att)
        x_out = x_out * spatial_att
        return x_out

class VGG16FPNBackbone(nn.Module):
    def __init__(self, out_channels=256):
        super().__init__()
        vgg = vgg16(weights=VGG16_Weights.IMAGENET1K_V1).features
        return_layers = {'16': 'c3', '23': 'c4', '30': 'c5'}
        self.body = IntermediateLayerGetter(vgg, return_layers=return_layers)

        in_channels_list = [256, 512, 512]
        self.fpn = FeaturePyramidNetwork(
            in_channels_list=in_channels_list,
            out_channels=out_channels
        )

        # CBAM on each pyramid output
        self.cbam3 = CBAM(256)
        self.cbam4 = CBAM(256)
        self.cbam5 = CBAM(256)

        self.fusion_conv = nn.Sequential(
            nn.Conv2d(256 * 3, 256, kernel_size=3, padding=1),
            nn.BatchNorm2d(256),
            nn.ReLU(inplace=True)
        )

    def forward(self, x):
        feats = self.body(x)
        fpn_feats = self.fpn(feats)

        # Apply CBAM
        p3 = self.cbam3(fpn_feats['c3'])
        p4 = self.cbam4(F.interpolate(fpn_feats['c4'], size=p3.shape[-2:], mode='nearest'))
        p5 = self.cbam5(F.interpolate(fpn_feats['c5'], size=p3.shape[-2:], mode='nearest'))

        concat_feats = torch.cat([p3, p4, p5], dim=1)
        fused = self.fusion_conv(concat_feats)

        fused = fused + p3  # residual connection
        return fused



class GroupActivityModel(nn.Module):
    def __init__(self, num_classes=8):
        super(GroupActivityModel, self).__init__()
        self.backbone = VGG16FPNBackbone(out_channels=256)
        feature_dim = 256 * 5 * 5
        self.attention = CBAM(256)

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
        features = self.attention(features)

        spatial_scale = 1.0 / 8
        boxes_flat = boxes.view(-1, 4)
        batch_idx = torch.arange(
            B, device=boxes.device
        ).unsqueeze(1).repeat(1, boxes.shape[1]).view(-1).float().unsqueeze(1)
        x1 = boxes_flat[:, 0]
        y1 = boxes_flat[:, 1]
        x2 = x1 + boxes_flat[:, 2]
        y2 = y1 + boxes_flat[:, 3]
        rois = torch.cat([
            batch_idx,
            x1.unsqueeze(1), y1.unsqueeze(1),
            x2.unsqueeze(1), y2.unsqueeze(1)
        ], dim=1)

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
            return group_feat  # 返回特征向量
        out = self.classifier(group_feat)
        return out


# 定义评估函数，用于评估模型在验证集上的性能
def evaluate(model, loader, criterion):
    model.eval()
    running_loss, correct, total = 0, 0, 0
    preds_all, labels_all = [], []

    with torch.no_grad():
        for images, boxes, actions, labels,video_ids,frame_ids in loader:
            images, boxes, labels = images.to(device), boxes.to(device), labels.to(device)
            outputs = model(images, boxes)
            loss = criterion(outputs, labels)
            running_loss += loss.item()
            _, preds = outputs.max(1)
            correct += preds.eq(labels).sum().item()
            total += labels.size(0)

            # 将预测结果和真实标签存储到列表中
            preds_all.append(preds.cpu())
            labels_all.append(labels.cpu())

    # 计算平均损失
    avg_loss = running_loss / len(loader)
    # 计算准确率
    acc = correct / total
    # 将所有预测结果和真实标签拼接成一维张量
    preds_all = torch.cat(preds_all)
    labels_all = torch.cat(labels_all)

    # 计算混淆矩阵
    conf_mat = confusion_matrix(labels_all, preds_all)
    return avg_loss, acc, conf_mat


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
                                      train_ids, transform=transform,use_augment=True)
    test_dataset = VolleyballDataset('/media/rose/f294ea1c-acf9-4f41-8085-a7454ce8af5a/catherine/jun/volleyball',
                                     test_ids, transform=transform,use_augment=False)
    print(len(train_dataset), len(test_dataset))

    train_loader = DataLoader(train_dataset, batch_size=32, shuffle=True, num_workers=4, pin_memory=True,
                              persistent_workers=True,worker_init_fn=worker_init_fn,generator=g)
    test_loader = DataLoader(test_dataset, batch_size=8, shuffle=False, num_workers=4, pin_memory=True,
                             persistent_workers=True,worker_init_fn=worker_init_fn,generator=g)


    # 创建模型实例，并将其移动到指定设备（GPU 或 CPU）
    model = GroupActivityModel(num_classes=8).to(device)
    criterion = LabelSmoothingCrossEntropy(epsilon=0.1).to(device)
    optimizer = optim.AdamW(model.parameters(), lr=1e-4, weight_decay=3e-4)

    # 假设你使用 60 个 epoch，总步数为每个 epoch 的 batch 数 × epoch 数
    steps_per_epoch = len(train_loader)
    scheduler = torch.optim.lr_scheduler.OneCycleLR(
        optimizer,
        max_lr=8e-4,
        steps_per_epoch=steps_per_epoch,
        epochs=NUM_EPOCHS,
        pct_start=0.3,  # 20% 升高到 max_lr，再逐步下降
        anneal_strategy='cos',
        div_factor=10.0,  # 初始 lr = max_lr / div_factor
        final_div_factor=1e4
    )

    # 初始化最佳准确率和最佳混淆矩阵
    best_acc = 0
    best_conf_mat = None
    best_epoch = 0
    # 用于记录训练过程中的损失和准确率
    history = {
        'train_loss': [],
        'val_loss': [],
        'train_acc': [],
        'val_acc': []
    }

    # 开始训练循环
    for epoch in range(NUM_EPOCHS):
        start_time = time.time()  # 记录epoch开始时间
        # 将模型设置为训练模式
        model.train()
        # 初始化训练损失总和、正确预测的样本数和总样本数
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

        # 计算训练集的平均损失和准确率
        train_loss = running_loss / len(train_loader)
        train_acc = correct / total
        # 记录训练集的损失和准确率
        history['train_loss'].append(train_loss)
        history['train_acc'].append(train_acc)

        # 在验证集上评估模型
        val_loss, val_acc, conf_mat = evaluate(model, test_loader, criterion)
        # 记录验证集的损失和准确率
        history['val_loss'].append(val_loss)
        history['val_acc'].append(val_acc)
        epoch_time = time.time() - start_time  # 计算耗时

        if val_acc > best_acc:
            best_acc = val_acc
            best_epoch = epoch + 1
            best_conf_mat = conf_mat
            torch.save(model.state_dict(), 'best_rgb_model.pth')
            print(f" New best at epoch {best_epoch}!")

        print(
            f"Epoch {epoch + 1} | Time: {epoch_time:.1f}s | "
            f"Train Loss {train_loss:.4f} | Train Acc {train_acc:.4f} | "
            f"Val Loss {val_loss:.4f} | Val Acc {val_acc:.4f} | "
            f"Best Acc: {best_acc:.4f} (epoch {best_epoch})")

    save_path = '/media/rose/f294ea1c-acf9-4f41-8085-a7454ce8af5a/catherine/ouyang/ProjectVD/rgb_metrics'
    plot_loss_acc(history, NUM_EPOCHS, save_path)
    plot_confusion_matrix(best_conf_mat, save_path)

    # 计算并输出MPCA
    per_class_acc = best_conf_mat.diagonal() / best_conf_mat.sum(axis=1)
    mpca = np.nanmean(per_class_acc)  # 自动忽略NaN（处理除零情况）
    print(f"\nBest Model MPCA: {mpca:.4f}")
