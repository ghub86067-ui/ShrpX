"""Patch tokenizer for images. Splits image into patches -> embeddings."""
from __future__ import annotations

import numpy as np
from PIL import Image


class PatchTokenizer:
    def __init__(self, patch_size=32, img_size=512, normalize=True):
        self.patch_size = patch_size
        self.img_size = img_size
        self.normalize = normalize
        if img_size % patch_size != 0:
            raise ValueError("img_size must be divisible by patch_size")
        self.grid = img_size // patch_size
        self.n_patches = self.grid ** 2

    def _load(self, path_or_img):
        if isinstance(path_or_img, Image.Image):
            img = path_or_img
        else:
            img = Image.open(path_or_img)
        img = img.convert("RGB").resize((self.img_size, self.img_size))
        arr = np.asarray(img, dtype=np.float32) / 255.0
        if self.normalize:
            mean = np.array([0.485, 0.456, 0.406], dtype=np.float32)
            std = np.array([0.229, 0.224, 0.225], dtype=np.float32)
            arr = (arr - mean) / std
        return arr

    def encode(self, path_or_img):
        arr = self._load(path_or_img)
        p = self.patch_size
        n = self.grid
        patches = np.zeros((self.n_patches, p, p, 3), dtype=np.float32)
        k = 0
        for i in range(n):
            for j in range(n):
                patches[k] = arr[i * p:(i + 1) * p, j * p:(j + 1) * p]
                k += 1
        return patches.reshape(self.n_patches, p * p * 3)
