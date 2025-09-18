# STGCN+多尺度时间卷机+CBAM 8340 8237
import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import Dataset, DataLoader
from sklearn.metrics import confusion_matrix
import torch.nn.functional as F
from plot_metrics import plot_loss_acc, plot_confusion_matrix
from ske_tgcn import ConvTemporalGraphical
from ske_dataset import VolleyballDataset
from ske_cbam import CBAM

# 设备配置
device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

class STGCN(nn.Module):
    def __init__(self, num_classes=8):
        super(STGCN, self).__init__()
        self.graph = Graph(num_node=18)
        A = torch.tensor(self.graph.A, dtype=torch.float32, requires_grad=False)
        self.register_buffer('A', A)

        self.st_gcn_networks = nn.ModuleList((
            st_gcn_bottleneck(3, 64, (9, 3), 1, residual=True),
            st_gcn_bottleneck(64, 64, (9, 3), 1),
            st_gcn_bottleneck(64, 64, (9, 3), 1),
            st_gcn_bottleneck(64, 64, (9, 3), 1),
            st_gcn_bottleneck(64, 128, (9, 3), 2),
            st_gcn_bottleneck(128, 128, (9, 3), 1),
            st_gcn_bottleneck(128, 128, (9, 3), 1),
            st_gcn_bottleneck(128, 256, (9, 3), 2),
            st_gcn_bottleneck(256, 256, (9, 3), 1),
            st_gcn_bottleneck(256, 256, (9, 3), 1),
        ))

        self.data_bn = nn.BatchNorm1d(3 * A.size(1))
        self.fcn = nn.Linear(256, num_classes)
        self.dropout = nn.Dropout(0.5)

    def forward(self, x, return_feature=False):
        N, C, T, V, M = x.size()
        x = x.permute(0, 4, 3, 1, 2).contiguous()
        x = x.view(N * M, V * C, T)
        x = self.data_bn(x)
        x = x.view(N, M, V, C, T)
        x = x.permute(0, 1, 3, 4, 2).contiguous()
        x = x.view(N * M, C, T, V)

        for gcn in self.st_gcn_networks:
            x, _ = gcn(x, self.A)

        x = F.avg_pool2d(x, x.size()[2:])
        x = x.view(N, M, -1)
        x = x.mean(dim=1)
        x = self.dropout(x)
        return x if return_feature else self.fcn(x)


class MultiScale_TemporalConv(nn.Module):
    def __init__(self, in_channels, out_channels, stride=1, dilations=[1, 2, 3], dropout=0.2):
        super(MultiScale_TemporalConv, self).__init__()
        self.branches = nn.ModuleList()

        for dilation in dilations:
            self.branches.append(
                nn.Sequential(
                    nn.Conv2d(
                        in_channels,
                        out_channels,
                        kernel_size=(3, 1),
                        stride=(stride, 1),
                        padding=(dilation, 0),
                        dilation=(dilation, 1)
                    ),
                    nn.BatchNorm2d(out_channels),
                    nn.ReLU(inplace=False),
                    nn.Dropout(dropout)
                )
            )

        self.fusion = nn.Sequential(
            nn.Conv2d(len(dilations) * out_channels, out_channels, kernel_size=1),
            nn.BatchNorm2d(out_channels),
            nn.ReLU(inplace=False)
        )

    def forward(self, x):
        out = [branch(x) for branch in self.branches]
        out = torch.cat(out, dim=1)
        out = self.fusion(out)
        return out


class st_gcn_bottleneck(nn.Module):
    def __init__(self, in_channels, out_channels, kernel_size, stride=1, dropout=0.2, residual=True):

        super().__init__()
        padding = ((kernel_size[0] - 1) // 2, 0)

        self.reduce = nn.Conv2d(in_channels, out_channels // 4, kernel_size=1)
        self.gcn = ConvTemporalGraphical(out_channels // 4, out_channels // 4, kernel_size[1])
        self.expand = nn.Conv2d(out_channels // 4, out_channels, kernel_size=1)

        self.bn = nn.BatchNorm2d(out_channels)
        self.relu = nn.ReLU(inplace=False)
        self.dropout = nn.Dropout(dropout)
        self.tcn = MultiScale_TemporalConv(out_channels, out_channels, stride=stride, dropout=dropout)
        self.cbam = CBAM(out_channels)

        if not residual:
            self.residual = nn.Sequential()  # 空模块，什么都不做
        elif in_channels == out_channels and stride == 1:
            self.residual = nn.Identity()
        else:
            self.residual = nn.Sequential(
                nn.Conv2d(in_channels, out_channels, kernel_size=1, stride=(stride, 1)),
                nn.BatchNorm2d(out_channels)
            )

    def forward(self, x, A):
        res = self.residual(x)
        x = self.reduce(x)
        x, _ = self.gcn(x, A)
        x = self.expand(x)
        x = self.bn(x)
        x = self.relu(x)
        x = self.cbam(x)
        x = self.tcn(x)
        x = x + res
        return self.relu(x), A


class Graph:
    def __init__(self, num_node=18):
        self.num_node = num_node
        self.root_node = 3
        self.A = self._build_adjacency_matrix()

    def _build_adjacency_matrix(self):
        physical_edges = [(4, 3), (3, 2), (7, 6), (6, 5), (13, 12), (12,11),
         (10, 9), (9, 8), (11, 5), (8, 2), (5, 1), (2, 1),
        (0, 1), (15, 0), (14, 0), (17, 15), (16, 14)]

        A = np.zeros((3, self.num_node, self.num_node))
        for i, j in physical_edges:
            A[0, i, j] = A[0, j, i] = 1

        centripetal_edges = self._get_centripetal_edges(physical_edges)
        for i, j in centripetal_edges:
            A[1, j, i] = 1

        A[2] = np.eye(self.num_node)
        return A

    def _get_centripetal_edges(self, physical_edges):
        node_levels = {}
        node_levels[self.root_node] = 0

        from collections import deque
        queue = deque([self.root_node])
        visited = {self.root_node}

        while queue:
            current = queue.popleft()
            for i, j in physical_edges:
                if i == current and j not in visited:
                    node_levels[j] = node_levels[i] + 1
                    visited.add(j)
                    queue.append(j)
                elif j == current and i not in visited:
                    node_levels[i] = node_levels[j] + 1
                    visited.add(i)
                    queue.append(i)

        centripetal_edges = []
        for i, j in physical_edges:
            if node_levels.get(i, 0) > node_levels.get(j, 0):
                centripetal_edges.append((i, j))
        return centripetal_edges



if __name__ == '__main__':
    # 超参数配置
    NUM_EPOCHS = 80
    activity_labels = ['r_set', 'r_spike', 'r-pass', 'r_winpoint',
                       'l_set', 'l-spike', 'l-pass', 'l_winpoint']

    # 数据加载
    train_ids = [1, 3, 6, 7, 10, 13, 15, 16, 18, 22, 23, 31, 32, 36, 38, 39, 40, 41, 42, 48, 50, 52, 53, 54,
                       0, 2, 8, 12, 17, 19, 24, 26, 27, 28, 30, 33, 46, 49, 51]
    test_ids = [4, 5, 9, 11, 14, 20, 21, 25, 29, 34, 35, 37, 43, 44, 45, 47]

    train_dataset = VolleyballDataset(
        root_dir='/media/rose/f294ea1c-acf9-4f41-8085-a7454ce8af5a/catherine/jun/data/skeleton_data_volleyball/volleyball_skeleton_data',
        video_ids=train_ids
    )
    test_dataset = VolleyballDataset(
        root_dir='/media/rose/f294ea1c-acf9-4f41-8085-a7454ce8af5a/catherine/jun/data/skeleton_data_volleyball/volleyball_skeleton_data',
        video_ids=test_ids
    )

    train_loader = DataLoader(train_dataset, batch_size=32, shuffle=True, num_workers=4)
    test_loader = DataLoader(test_dataset, batch_size=8, shuffle=False, num_workers=4)

    # 模型初始化
    model = STGCN(num_classes=8).to(device)
    optimizer = optim.Adam(model.parameters(), lr=1e-3, weight_decay=1e-4)
    criterion = nn.CrossEntropyLoss(label_smoothing=0.1)
    total_steps = NUM_EPOCHS * len(train_loader)
    scheduler = torch.optim.lr_scheduler.OneCycleLR(
        optimizer,
        max_lr=0.01,
        total_steps=total_steps,
        pct_start=0.3,
        anneal_strategy='cos',
        cycle_momentum=False
    )

    # 训练循环
    best_acc = 0.0
    history = {'train_loss': [], 'train_acc': [], 'val_loss': [], 'val_acc': []}

    for epoch in range(NUM_EPOCHS):
        print(f"Epoch {epoch + 1}, LR: {optimizer.param_groups[0]['lr']:.6f}")
        model.train()
        total_loss, total_correct, total_samples = 0.0, 0, 0

        for inputs, labels, video_ids,frame_ids in train_loader:
            inputs, labels = inputs.to(device), labels.to(device)

            optimizer.zero_grad()
            outputs = model(inputs)
            loss = criterion(outputs, labels)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
            scheduler.step()
            total_loss += loss.item() * inputs.size(0)
            total_correct += (outputs.argmax(1) == labels).sum().item()
            total_samples += labels.size(0)

        # 验证阶段
        model.eval()
        test_loss, test_correct, test_total = 0.0, 0, 0
        with torch.no_grad():
            for inputs, labels, video_ids, frame_ids in test_loader:
                inputs, labels = inputs.to(device), labels.to(device)
                outputs = model(inputs)
                test_loss += criterion(outputs, labels).item() * inputs.size(0)
                test_correct += (outputs.argmax(1) == labels).sum().item()
                test_total += labels.size(0)

        # 记录指标
        train_loss = total_loss / total_samples
        train_acc = total_correct / total_samples
        test_loss = test_loss / test_total
        test_acc = test_correct / test_total

        history['train_loss'].append(train_loss)
        history['train_acc'].append(train_acc)
        history['val_loss'].append(test_loss)
        history['val_acc'].append(test_acc)

        # 保存最佳模型
        if test_acc > best_acc:
            best_acc = test_acc
            torch.save(model.state_dict(), 'best_ske_model.pth')

        print(f"Epoch {epoch + 1} | "
              f"Train Loss: {train_loss:.4f} | Train Acc: {train_acc:.4f} | "
              f"Test Loss: {test_loss:.4f} | Test Acc: {test_acc:.4f} | "
              f"Best Acc: {best_acc:.4f}")

    # 最终评估
    model.load_state_dict(torch.load('best_ske_model.pth', weights_only=True))
    model.eval()
    all_preds, all_labels = [], []

    with torch.no_grad():
        for inputs, labels,video_ids, frame_ids in test_loader:
            inputs = inputs.to(device)
            outputs = model(inputs)
            all_preds.extend(outputs.argmax(1).cpu().numpy())
            all_labels.extend(labels.cpu().numpy())

    # 生成可视化
    cm = confusion_matrix(all_labels, all_preds)
    save_path = '/media/rose/f294ea1c-acf9-4f41-8085-a7454ce8af5a/catherine/ouyang/ProjectVD/ske_metrics'
    plot_loss_acc(history, NUM_EPOCHS, save_path)
    plot_confusion_matrix(cm, save_path)

    per_class_acc = cm.diagonal() / cm.sum(axis=1)
    mpca = np.nanmean(per_class_acc)
    print(f"\nBest Model MPCA: {mpca:.4f}")