#add vs concat
import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score
from sklearn.preprocessing import StandardScaler


# ---------- 1. 加载并对齐特征 ----------
def load_and_align_features(rgb_path, ske_path):
    # 加载原始数据
    rgb_data = np.load(rgb_path, allow_pickle=True)
    ske_data = np.load(ske_path, allow_pickle=True)

    # 构建索引字典：{(video_id, frame_id): feature}
    rgb_dict = {(x['video_id'], x['frame_id']): x for x in rgb_data}
    ske_dict = {(x['video_id'], x['frame_id']): x for x in ske_data}

    # 找到共有的键（对齐的样本）
    common_keys = sorted(set(rgb_dict.keys()) & set(ske_dict.keys()))

    # 按共同键提取特征和标签
    aligned_features_rgb = []
    aligned_features_ske = []
    aligned_labels = []
    for k in common_keys:
        aligned_features_rgb.append(rgb_dict[k]['feature'])
        aligned_features_ske.append(ske_dict[k]['feature'])
        aligned_labels.append(rgb_dict[k]['label'])  # 假设标签在RGB数据中

    return (
        np.array(aligned_features_rgb),
        np.array(aligned_features_ske),
        np.array(aligned_labels)
    )


# ---------- 2. 融合与标准化 ----------
def fuse_and_scale(rgb_train, ske_train, rgb_test, ske_test, mode='add'):
    # 标准化每个模态
    scaler_rgb = StandardScaler().fit(rgb_train)
    rgb_train_scaled = scaler_rgb.transform(rgb_train)
    rgb_test_scaled = scaler_rgb.transform(rgb_test)

    scaler_ske = StandardScaler().fit(ske_train)
    ske_train_scaled = scaler_ske.transform(ske_train)
    ske_test_scaled = scaler_ske.transform(ske_test)

    # 融合
    if mode == 'add':
        fused_train = rgb_train_scaled + ske_train_scaled
        fused_test = rgb_test_scaled + ske_test_scaled
    elif mode == 'concat':
        fused_train = np.concatenate([rgb_train_scaled, ske_train_scaled], axis=1)
        fused_test = np.concatenate([rgb_test_scaled, ske_test_scaled], axis=1)
    else:
        raise ValueError("Invalid fusion mode")
    return fused_train, fused_test


# ---------- 3. 主流程 ----------
if __name__ == '__main__':
    RGB_TRAIN_FEAT = 'rgb_features_train.npy'
    RGB_TEST_FEAT = 'rgb_features_test.npy'
    SKE_TRAIN_FEAT = 'ske_features_train.npy'
    SKE_TEST_FEAT = 'ske_features_test.npy'

    # 加载并对齐训练集和测试集
    rgb_train, ske_train, labels_train = load_and_align_features(RGB_TRAIN_FEAT, SKE_TRAIN_FEAT)
    rgb_test, ske_test, labels_test = load_and_align_features(RGB_TEST_FEAT, SKE_TEST_FEAT)

    print(f"训练集对齐后样本数: {len(rgb_train)}")
    print(f"测试集对齐后样本数: {len(rgb_test)}")


    # 单模态评估（标准化后）
    def evaluate_single(X_train, y_train, X_test, y_test, title):
        clf = LogisticRegression(max_iter=200, solver='lbfgs')
        clf.fit(X_train, y_train)
        preds = clf.predict(X_test)
        acc = accuracy_score(y_test, preds)
        print(f"{title} Accuracy: {acc * 100:.2f}%")
        return acc


    # 标准化单模态数据
    scaler = StandardScaler()
    rgb_train_scaled = scaler.fit_transform(rgb_train)
    rgb_test_scaled = scaler.transform(rgb_test)
    evaluate_single(rgb_train_scaled, labels_train, rgb_test_scaled, labels_test, 'RGB Only')

    scaler = StandardScaler()
    ske_train_scaled = scaler.fit_transform(ske_train)
    ske_test_scaled = scaler.transform(ske_test)
    evaluate_single(ske_train_scaled, labels_train, ske_test_scaled, labels_test, 'Skeleton Only')

    # 融合评估
    add_train, add_test = fuse_and_scale(rgb_train, ske_train, rgb_test, ske_test, mode='add')
    evaluate_single(add_train, labels_train, add_test, labels_test, 'Add Fusion')

    concat_train, concat_test = fuse_and_scale(rgb_train, ske_train, rgb_test, ske_test, mode='concat')
    evaluate_single(concat_train, labels_train, concat_test, labels_test, 'Concat Fusion')