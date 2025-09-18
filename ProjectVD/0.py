# 数据增强可视化
import os
from PIL import Image, ImageOps
import torch
import numpy as np
from torchvision.transforms import functional as F

# ====== 配置路径 ======
image_path = "/Users/ouyanglinxuan/Desktop/133540.jpg"   # 原始图片路径
output_dir = "augmented_outputs_max"    # 输出目录
os.makedirs(output_dir, exist_ok=True)

# ====== 加载图片和准备dummy bbox ======
img = Image.open(image_path).convert("RGB")
dummy_boxes = torch.tensor([[0, 0, 1, 1]], dtype=torch.float32)
img_name = os.path.splitext(os.path.basename(image_path))[0]

# ====== 辅助函数 ======
def transform_affine(img, matrix):
    inv_matrix = np.linalg.inv(matrix)
    coeffs = inv_matrix[:2].reshape(-1)
    return img.transform(img.size, Image.AFFINE, data=coeffs, resample=Image.BILINEAR)

# ====== 增强函数列表（最大程度） ======
def identity(img): return img

def shear_x(img):  # max ~ 0.3
    matrix = np.array([[1, 0.2, 0], [0, 1, 0], [0, 0, 1]])
    return transform_affine(img, matrix)

def shear_y(img):
    matrix = np.array([[1, 0, 0], [0.2, 1, 0], [0, 0, 1]])
    return transform_affine(img, matrix)

def translate_x(img):
    pixels = 0.2 * img.width
    matrix = np.array([[1, 0, pixels], [0, 1, 0], [0, 0, 1]])
    return transform_affine(img, matrix)

def translate_y(img):
    pixels = 0.2 * img.height
    matrix = np.array([[1, 0, 0], [0, 1, pixels], [0, 0, 1]])
    return transform_affine(img, matrix)

def rotate(img):
    angle = 30  # max ±30 degrees
    w, h = img.size
    cx, cy = w / 2, h / 2
    theta = np.radians(angle)
    matrix = np.array([
        [np.cos(theta), -np.sin(theta), (1 - np.cos(theta)) * cx + np.sin(theta) * cy],
        [np.sin(theta),  np.cos(theta), (1 - np.cos(theta)) * cy - np.sin(theta) * cx],
        [0, 0, 1]
    ])
    return transform_affine(img, matrix)

# def autocontrast(img): return ImageOps.autocontrast(img)
def autocontrast(img):
    img = F.adjust_brightness(img, 0.1)  # 人为制造对比度问题
    return ImageOps.autocontrast(img)
def equalize(img): return ImageOps.equalize(img)
def solarize(img): return ImageOps.solarize(img, threshold=64)  # low threshold = strong effect
def posterize(img): return ImageOps.posterize(img, bits=2)       # fewer bits = stronger effect
def contrast(img): return F.adjust_contrast(img, 2.0)            # 2x contrast
def color(img): return F.adjust_saturation(img, 2.0)             # 2x saturation
def brightness(img): return F.adjust_brightness(img, 2.0)        # 2x brighter
def sharpness(img): return F.adjust_sharpness(img, 10.0)          # 2x sharp

# ====== 映射操作函数 ======
ops = {
    'identity': identity,
    'shear_x': shear_x,
    'shear_y': shear_y,
    'translate_x': translate_x,
    'translate_y': translate_y,
    'rotate': rotate,
    'autocontrast': autocontrast,
    'equalize': equalize,
    'solarize': solarize,
    'posterize': posterize,
    'contrast': contrast,
    'color': color,
    'brightness': brightness,
    'sharpness': sharpness,
}

# ====== 应用所有增强并保存 ======
for name, op in ops.items():
    img_aug = op(img.copy())
    out_path = os.path.join(output_dir, f"{img_name}_aug_{name}.jpg")
    img_aug.save(out_path)
    print(f"Saved: {out_path}")
