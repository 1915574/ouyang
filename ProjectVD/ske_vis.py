# 我来帮用户把骨架可视化代码改成可重复用的版本，支持保存到指定文件夹，并自动根据 JSON 文件名生成 PNG 名字。
import os
import json
import matplotlib.pyplot as plt
import numpy as np

# 自定义连接规则
CUSTOM_CONNECTIONS = [
    (4, 3), (3, 2), (7, 6), (6, 5), (13, 12), (12, 11),
    (10, 9), (9, 8), (11, 5), (8, 2), (5, 1), (2, 1),
    (0, 1), (15, 0), (14, 0), (17, 15), (16, 14)
]

def visualize_custom_skeleton(data_path, save_dir):
    # 保证输出文件夹存在
    os.makedirs(save_dir, exist_ok=True)

    with open(data_path, 'r') as f:
        data = json.load(f)

    fig = plt.figure(figsize=(16, 9))
    ax = plt.gca()
    ax.set_aspect('equal')

    color_map = plt.cm.gist_rainbow(np.linspace(0, 1, 11))
    all_x, all_y = [], []

    for person_idx in range(data["bboxes_num"]):
        if person_idx >= len(data["keypoints"]):
            break

        kps_array = np.array(data["keypoints"][person_idx][0])
        image_height = 720
        kps_array[:, 1] = image_height - kps_array[:, 1]

        valid_indices = [i for i, kp in enumerate(kps_array) if np.any(kp != 0) and kp[2] > 0.1]
        if not valid_indices:
            continue

        current_color = color_map[person_idx % 11]
        marker_size = 70

        for idx in valid_indices:
            x, y = kps_array[idx, 0], kps_array[idx, 1]
            all_x.append(x)
            all_y.append(y)
            plt.scatter(x, y, color=current_color, s=marker_size, edgecolor='white', zorder=3,
                        alpha=0.9 if kps_array[idx, 2] > 0.3 else 0.4)

        for (start, end) in CUSTOM_CONNECTIONS:
            if (start < len(kps_array) and end < len(kps_array)
                    and kps_array[start, 2] > 0.1 and kps_array[end, 2] > 0.1):
                xs = [kps_array[start, 0], kps_array[end, 0]]
                ys = [kps_array[start, 1], kps_array[end, 1]]
                all_x.extend(xs)
                all_y.extend(ys)
                plt.plot(xs, ys, color=current_color, linewidth=2.2,
                         linestyle='--' if person_idx % 2 else '-',
                         alpha=0.8 if (kps_array[start, 2] > 0.3 and kps_array[end, 2] > 0.3) else 0.3)

    if all_x and all_y:
        min_x, max_x = min(all_x), max(all_x)
        min_y, max_y = min(all_y), max(all_y)

        center_x = (min_x + max_x) / 2
        center_y = (min_y + max_y) / 2

        width = max_x - min_x
        height = max_y - min_y
        aspect = 16 / 9

        if width / height > aspect:
            new_height = width / aspect
            min_y = center_y - new_height / 2
            max_y = center_y + new_height / 2
        else:
            new_width = height * aspect
            min_x = center_x - new_width / 2
            max_x = center_x + new_width / 2

        plt.xlim(min_x, max_x)
        plt.ylim(min_y, max_y)

    plt.xticks([])
    plt.yticks([])

    for spine in ax.spines.values():
        spine.set_visible(True)
        spine.set_color('black')
        spine.set_linewidth(4)

    # 自动用 JSON 文件名生成 PNG 名称
    base_name = os.path.basename(data_path).replace('.json', '.png')
    save_path = os.path.join(save_dir, base_name)

    plt.savefig(save_path, dpi=300, bbox_inches='tight', pad_inches=0)
    print(f"可视化完成，已保存：{save_path}")
    plt.close()

# 使用示例（此行执行前请先替换路径）
visualize_custom_skeleton('/Users/ouyanglinxuan/PycharmProjects/数据集/volleyball_skeleton_data/0/62118/62113.json',
                          '/Users/ouyanglinxuan/PycharmProjects/ProjectVD/ske_vis')

