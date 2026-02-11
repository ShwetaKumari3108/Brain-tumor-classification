import sys
import os
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

import torch
import cv2
import numpy as np
from models.image_segmentation import UNet
from models.image_classification import ImageClassifier

# -------- LOAD MODELS --------
seg_model = UNet()
seg_model.load_state_dict(torch.load("seg_model.pth", map_location="cpu"))
seg_model.eval()

CLASS_NAMES = {
    0: "Class A",
    1: "Class B",
    2: "Class C"
}

# ⚠️ IMPORTANT: number of classes must match training
NUM_CLASSES =  3
cls_model = ImageClassifier(num_classes=NUM_CLASSES)
cls_model.load_state_dict(torch.load("cls_model.pth", map_location="cpu"))
cls_model.eval()

# -------- PIPELINE --------
def image_pipeline(image_path):
    image = cv2.imread(image_path)
    if image is None:
        raise ValueError("Could not read image")

    image = cv2.resize(image, (128,128))
    image = image / 255.0
    image = torch.tensor(image).permute(2,0,1).float().unsqueeze(0)

    # Segmentation
    with torch.no_grad():
        mask = seg_model(image)

    # Apply mask
    roi = image * mask

    # Classification
    with torch.no_grad():
        logits = cls_model(roi)
        probs = torch.softmax(logits, dim=1)
    
    return {
        "segmented_pixels": int(mask.sum().item()),
        "predicted_class": int(probs.argmax()),
        "confidence": float(probs.max())
    }
