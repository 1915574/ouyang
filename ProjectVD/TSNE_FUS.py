# 融合之后的可视化
import numpy as np
import matplotlib.pyplot as plt
from sklearn.manifold import TSNE
from sklearn.preprocessing import StandardScaler

# 可选：你的标签名，如果有的话（不然就用 Class 0~7）
GROUP_ACTIONS = ['r_set',  'r_spike', 'r_pass','r_winpoint', 'l_set', 'l_spike','l_pass',  'l_winpoint']

# ---------- 1. 加载并对齐特征 ----------
def load_and_align_features(rgb_path, ske_path):
    rgb_data = np.load(rgb_path, allow_pickle=True)
    ske_data = np.load(ske_path, allow_pickle=True)

    rgb_dict = {(x['video_id'], x['frame_id']): x for x in rgb_data}
    ske_dict = {(x['video_id'], x['frame_id']): x for x in ske_data}

    common_keys = sorted(set(rgb_dict.keys()) & set(ske_dict.keys()))

    aligned_features_rgb = []
    aligned_features_ske = []
    aligned_labels = []
    for k in common_keys:
        aligned_features_rgb.append(rgb_dict[k]['feature'])
        aligned_features_ske.append(ske_dict[k]['feature'])
        aligned_labels.append(rgb_dict[k]['label'])  # 标签在 RGB 中

    return (
        np.array(aligned_features_rgb),
        np.array(aligned_features_ske),
        np.array(aligned_labels)
    )

# ---------- 2. 标准化 + 融合 ----------
def fuse_and_scale(rgb, ske, w_rgb=0.4, w_ske=0.6):
    rgb = StandardScaler().fit_transform(rgb)
    ske = StandardScaler().fit_transform(ske)
    return w_rgb * rgb + w_ske * ske

# ---------- 3. 可视化 ----------
def tsne_visualize(fused_feat, labels, out_path='tsne_embedding_axis_fused.png'):
    tsne = TSNE(n_components=2, perplexity=30, n_iter=1000, init='pca', learning_rate='auto', random_state=42)
    emb2d = tsne.fit_transform(fused_feat)

    plt.figure(figsize=(10, 8))
    scatter = plt.scatter(
        emb2d[:, 0], emb2d[:, 1],
        c=labels,
        cmap='tab10' if len(set(labels)) <= 10 else 'tab20',
        alpha=0.8,
        s=24,
    )

    handles, _ = scatter.legend_elements()
    class_names = GROUP_ACTIONS if len(GROUP_ACTIONS) == len(set(labels)) else [f'Class {i}' for i in sorted(set(labels))]
    plt.legend(handles, class_names, title='Classes', loc='best', fontsize=9)

    plt.grid(False)
    plt.xlabel('')
    plt.ylabel('')
    plt.title('')
    plt.tight_layout()
    plt.savefig(out_path, dpi=300)
    plt.show()
    print(f"✅ 融合特征 t-SNE 图已保存为 {out_path}")

# ---------- 4. 主函数 ----------
if __name__ == '__main__':
    rgb_test_path = 'rgb_features_test.npy'
    ske_test_path = 'ske_features_test.npy'

    rgb_test, ske_test, labels_test = load_and_align_features(rgb_test_path, ske_test_path)
    fused_test = fuse_and_scale(rgb_test, ske_test, w_rgb=0.4, w_ske=0.6)

    tsne_visualize(fused_test, labels_test)
