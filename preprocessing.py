# Install Packages

# Import & config paths
import os
from pathlib import Path
import cv2
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from tqdm import tqdm
from skimage import exposure
import random
RANDOM_SEED = 42
random.seed(RANDOM_SEED)

# ====== EDIT THIS PATH to your dataset root ======
ROOT_DIR = Path("/content/drive/MyDrive/Flood Area Segmentation")   # <<-- change if needed
IMAGE_DIR = ROOT_DIR / "/content/drive/MyDrive/Flood Area Segmentation/Flood Area Segmentation/Image"
MASK_DIR = ROOT_DIR / "/content/drive/MyDrive/Flood Area Segmentation/Flood Area Segmentation/Mask"

# outputs
PREPROC_DIR = ROOT_DIR / "preprocessed"
PREPROC_IMAGE_DIR = PREPROC_DIR / "Image"
PREPROC_MASK_DIR = PREPROC_DIR / "Mask"
REPORTS_DIR = ROOT_DIR / "reports"

for p in (PREPROC_IMAGE_DIR, PREPROC_MASK_DIR, REPORTS_DIR):
    p.mkdir(parents=True, exist_ok=True)

# Target shape (width, height) for model input — change if teammates request other size
TARGET_SIZE = (512, 512)
print("ROOT:", ROOT_DIR)
print("Image:", IMAGE_DIR.exists(), "Mask:", MASK_DIR.exists())

# Small helpers
def list_images(folder, exts={'.png', '.jpg', '.jpeg', '.tif', '.bmp'}):
    p = Path(folder)
    if not p.exists():
        return []
    files = [f for f in p.iterdir() if f.suffix.lower() in exts]
    files.sort()
    return files

def read_image(path, color_mode='rgb'):
    arr = cv2.imdecode(np.fromfile(str(path), dtype=np.uint8), cv2.IMREAD_UNCHANGED)
    if arr is None:
        raise ValueError(f"Can't read image: {path}")
    if color_mode == 'rgb' and len(arr.shape) == 3:
        return cv2.cvtColor(arr, cv2.COLOR_BGR2RGB)
    return arr

def read_mask(path):
    arr = cv2.imdecode(np.fromfile(str(path), dtype=np.uint8), cv2.IMREAD_UNCHANGED)
    if arr is None:
        raise ValueError(f"Can't read mask: {path}")
    if len(arr.shape) == 3:
        arr = cv2.cvtColor(arr, cv2.COLOR_BGR2GRAY)
    return arr

# dataset preview
image_files = list_images(IMAGE_DIR)
mask_files = list_images(MASK_DIR)

print(f"Found {len(image_files)} images, {len(mask_files)} masks.")

# show up to 3 samples (image, mask, overlay)
n = min(3, len(image_files))
if n == 0:
    print("No images found — check ROOT_DIR path.")
else:
    fig, axs = plt.subplots(n, 3, figsize=(12, 4*n))
    for i in range(n):
        img_path = image_files[i]
        img = read_image(img_path, color_mode='rgb')
        axs[i,0].imshow(img); axs[i,0].set_title(img_path.name); axs[i,0].axis('off')
        # find mask with same stem
        mask_path = next((m for m in mask_files if m.stem == img_path.stem), None)
        if mask_path is None:
            axs[i,1].text(0.5,0.5, "No mask found", ha='center'); axs[i,1].axis('off')
            axs[i,2].axis('off')
        else:
            m = read_mask(mask_path)
            axs[i,1].imshow(m, cmap='gray'); axs[i,1].set_title(mask_path.name); axs[i,1].axis('off')
            # overlay (resize mask if needed)
            if m.shape != img.shape[:2]:
                m_r = cv2.resize(m, (img.shape[1], img.shape[0]), interpolation=cv2.INTER_NEAREST)
            else:
                m_r = m
            overlay = img.copy()
            overlay[m_r==255] = (255,0,0)
            axs[i,2].imshow(overlay); axs[i,2].set_title("Overlay"); axs[i,2].axis('off')
    plt.tight_layout()
    plt.show()

    # Mask standardization function
    def standardize_mask(mask, target_size=TARGET_SIZE):
    # ensure grayscale
    if len(mask.shape) == 3:
        mask = cv2.cvtColor(mask, cv2.COLOR_BGR2GRAY)
    # threshold to binary (0 or 255)
    _, mask_bin = cv2.threshold(mask, 127, 255, cv2.THRESH_BINARY)
    # resize using nearest neighbor
    mask_resized = cv2.resize(mask_bin, target_size, interpolation=cv2.INTER_NEAREST)
    return mask_resized
