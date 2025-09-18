import os
import random
import torch
import numpy as np
from torchvision import transforms
from torchvision.transforms import functional as F
from PIL import Image, ImageDraw, ImageOps

class CustomAugment:
    def __init__(self, seed=42):
        self.augment_list = [
            'identity',
            'shear_x',
            'shear_y',
            'translate_x',
            'translate_y',
            'autocontrast',
            'equalize',
            'solarize',
            'posterize',
            'contrast',
            'color',
            'brightness',
            'sharpness',
            'rotate',
        ]
        self.selected_ops = []
        self.rng = random.Random(seed)
        self.np_rng = np.random.default_rng(seed)

    def __call__(self, img, boxes):
        ops = self.rng.sample(self.augment_list, 2)
        self.selected_ops = ops
        for op_name in ops:
            img, boxes = getattr(self, op_name)(img, boxes)
        return img, boxes

    def apply_affine_to_boxes(self, boxes, matrix, img_width, img_height):
        num_boxes = boxes.shape[0]
        new_boxes = []
        for i in range(num_boxes):
            x, y, w, h = boxes[i]
            corners = np.array([
                [x, y, 1],
                [x + w, y, 1],
                [x, y + h, 1],
                [x + w, y + h, 1]
            ])
            transformed = np.dot(corners, matrix.T)
            x_min = np.min(transformed[:, 0])
            y_min = np.min(transformed[:, 1])
            x_max = np.max(transformed[:, 0])
            y_max = np.max(transformed[:, 1])

            # 裁剪到有效图像区域
            x_min = np.clip(x_min, 0, img_width)
            y_min = np.clip(y_min, 0, img_height)
            x_max = np.clip(x_max, 0, img_width)
            y_max = np.clip(y_max, 0, img_height)

            new_w = max(x_max - x_min, 0)
            new_h = max(y_max - y_min, 0)
            new_boxes.append([x_min, y_min, new_w, new_h])
        return torch.tensor(new_boxes, dtype=torch.float32)

    def transform_image_pil(self, img, matrix):
        inv_matrix = np.linalg.inv(matrix)
        coeffs = inv_matrix[:2].reshape(-1)
        return img.transform(img.size, Image.AFFINE, data=coeffs, resample=Image.BILINEAR)

    def identity(self, img, boxes):
        return img, boxes

    def shear_x(self, img, boxes):
        level = self.rng.uniform(-0.3, 0.3)
        matrix = np.array([
            [1, level, 0],
            [0, 1, 0],
            [0, 0, 1]
        ])
        img = self.transform_image_pil(img, matrix)
        width, height = img.size
        boxes = self.apply_affine_to_boxes(boxes, matrix, width, height)
        return img, boxes

    def shear_y(self, img, boxes):
        level = self.rng.uniform(-0.3, 0.3)
        matrix = np.array([
            [1, 0, 0],
            [level, 1, 0],
            [0, 0, 1]
        ])
        img = self.transform_image_pil(img, matrix)
        width, height = img.size
        boxes = self.apply_affine_to_boxes(boxes, matrix, width, height)
        return img, boxes

    def translate_x(self, img, boxes):
        level = self.rng.uniform(-0.2, 0.2)
        pixels = level * img.width
        matrix = np.array([
            [1, 0, pixels],
            [0, 1, 0],
            [0, 0, 1]
        ])
        img = self.transform_image_pil(img, matrix)
        width, height = img.size
        boxes = self.apply_affine_to_boxes(boxes, matrix, width, height)
        return img, boxes

    def translate_y(self, img, boxes):
        level = self.rng.uniform(-0.2, 0.2)
        pixels = level * img.height
        matrix = np.array([
            [1, 0, 0],
            [0, 1, pixels],
            [0, 0, 1]
        ])
        img = self.transform_image_pil(img, matrix)
        width, height = img.size
        boxes = self.apply_affine_to_boxes(boxes, matrix, width, height)
        return img, boxes

    def rotate(self, img, boxes):
        angle = self.rng.uniform(-30, 30)
        w, h = img.size
        cx, cy = w / 2, h / 2

        theta = np.radians(angle)
        rotation_matrix = np.array([
            [np.cos(theta), -np.sin(theta), (1 - np.cos(theta)) * cx + np.sin(theta) * cy],
            [np.sin(theta), np.cos(theta), (1 - np.cos(theta)) * cy - np.sin(theta) * cx],
            [0, 0, 1]
        ])

        img = self.transform_image_pil(img, rotation_matrix)
        new_w, new_h = img.size
        boxes = self.apply_affine_to_boxes(boxes, rotation_matrix, new_w, new_h)
        return img, boxes

    # 保持其他颜色增强方法不变
    def autocontrast(self, img, boxes):
        return ImageOps.autocontrast(img), boxes

    def equalize(self, img, boxes):
        return ImageOps.equalize(img), boxes

    def solarize(self, img, boxes):
        return ImageOps.solarize(img, self.rng.randint(64, 192)), boxes

    def posterize(self, img, boxes):
        return ImageOps.posterize(img, self.rng.randint(2, 6)), boxes

    def contrast(self, img, boxes):
        return F.adjust_contrast(img, self.rng.uniform(0.5, 2.0)), boxes

    def color(self, img, boxes):
        return F.adjust_saturation(img, self.rng.uniform(0.5, 2.0)), boxes

    def brightness(self, img, boxes):
        return F.adjust_brightness(img, self.rng.uniform(0.5, 2.0)), boxes

    def sharpness(self, img, boxes):
        return F.adjust_sharpness(img, self.rng.uniform(0.5, 2.0)), boxes