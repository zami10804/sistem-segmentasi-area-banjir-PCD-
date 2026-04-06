import cv2
import os

def read_image(path):
    img = cv2.imread(path)
    return cv2.cvtColor(img, cv2.COLOR_BGR2RGB)

def read_mask(path):
    mask = cv2.imread(path, cv2.IMREAD_GRAYSCALE)
    return (mask > 127).astype("uint8")

def ensure_dir(path):
    os.makedirs(path, exist_ok=True)
