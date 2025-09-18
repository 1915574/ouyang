import numpy as np
from sklearn.svm import SVC
from xgboost import XGBClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.neural_network import MLPClassifier
from sklearn.metrics import accuracy_score
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression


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

# ---------- 3. 主流程（多分类器评估） ----------
if __name__ == '__main__':
    RGB_TRAIN_FEAT = 'rgb_features_train.npy'
    RGB_TEST_FEAT = 'rgb_features_test.npy'
    SKE_TRAIN_FEAT = 'ske_features_train.npy'
    SKE_TEST_FEAT = 'ske_features_test.npy'

    # 加载并对齐数据
    rgb_train, ske_train, labels_train = load_and_align_features(RGB_TRAIN_FEAT, SKE_TRAIN_FEAT)
    rgb_test, ske_test, labels_test = load_and_align_features(RGB_TEST_FEAT, SKE_TEST_FEAT)

    # 定义所有分类器
    classifiers = {
        "SVM": SVC(kernel='sigmoid', C=1.0, gamma='scale'),
        "XGBoost": XGBClassifier(n_estimators=100, learning_rate=0.1,  eval_metric='logloss'),
        "Random Forest": RandomForestClassifier(n_estimators=100, max_depth=None),
        "Logistic Regression": LogisticRegression(max_iter=1000)  # 保留原版对比
    }


    # 定义评估函数
    from sklearn.metrics import confusion_matrix


    def evaluate_model(model, X_train, y_train, X_test, y_test, title):
        model.fit(X_train, y_train)
        preds = model.predict(X_test)
        acc = accuracy_score(y_test, preds)

        # ==== MPCA 计算 ====
        cm = confusion_matrix(y_test, preds)
        with np.errstate(divide='ignore', invalid='ignore'):
            class_acc = cm.diagonal() / cm.sum(axis=1)
            class_acc = np.nan_to_num(class_acc)  # 避免除以 0 的情况
        mpca = np.mean(class_acc)

        print(f"{title} [{type(model).__name__}] Accuracy: {acc * 100:.2f}%, MPCA: {mpca * 100:.2f}%")
        return acc, mpca


    # 标准化单模态数据（所有分类器共享）
    scaler = StandardScaler()
    rgb_train_scaled = scaler.fit_transform(rgb_train)
    rgb_test_scaled = scaler.transform(rgb_test)

    scaler_ske = StandardScaler()
    ske_train_scaled = scaler_ske.fit_transform(ske_train)
    ske_test_scaled = scaler_ske.transform(ske_test)

    # 融合特征（Add和Concat）
    add_train, add_test = fuse_and_scale(rgb_train, ske_train, rgb_test, ske_test, mode='add')
    concat_train, concat_test = fuse_and_scale(rgb_train, ske_train, rgb_test, ske_test, mode='concat')

    # 对所有分类器循环评估
    for clf_name, clf in classifiers.items():
        print(f"\n=== 评估分类器: {clf_name} ===")

        # 单模态评估
        # evaluate_model(clf, rgb_train_scaled, labels_train, rgb_test_scaled, labels_test, "RGB Only")
        # evaluate_model(clf, ske_train_scaled, labels_train, ske_test_scaled, labels_test, "Skeleton Only")

        # 融合评估
        evaluate_model(clf, add_train, labels_train, add_test, labels_test, "Add Fusion")
        evaluate_model(clf, concat_train, labels_train, concat_test, labels_test, "Concat Fusion")