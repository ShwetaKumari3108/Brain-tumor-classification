import torch
import cv2
import numpy as np
from torch.utils.data import Dataset
from pycocotools.coco import COCO

class CocoSegmentationDataset(Dataset):
    def __init__(self, img_dir, ann_file):
        self.coco = COCO(ann_file)
        self.img_dir = img_dir
        self.image_ids = self.coco.getImgIds()

    def __len__(self):
        return len(self.image_ids)

    def __getitem__(self, idx):
        img_id = self.image_ids[idx]
        img_info = self.coco.loadImgs(img_id)[0]

        img_path = f"{self.img_dir}/{img_info['file_name']}"
        image = cv2.imread(img_path)
        image = cv2.resize(image, (224,224))
        image = image / 255.0
        image = torch.tensor(image).permute(2,0,1).float()

        ann_ids = self.coco.getAnnIds(imgIds=img_id)
        anns = self.coco.loadAnns(ann_ids)

        mask = np.zeros((img_info["height"], img_info["width"]))
        labels = []

        for ann in anns:
            mask = np.maximum(mask, self.coco.annToMask(ann))
            labels.append(ann["category_id"])

        mask = cv2.resize(mask, (224,224))
        mask = torch.tensor(mask).unsqueeze(0).float()

        # take first label (single-class assumption)
        label = labels[0] if labels else 0

        return image, mask, label
