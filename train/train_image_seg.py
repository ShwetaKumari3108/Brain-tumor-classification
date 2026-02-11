import sys
import os

PROJECT_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
sys.path.insert(0, PROJECT_ROOT)

import torch
from torch.utils.data import DataLoader
from models.image_segmentation import UNet
from train.coco_dataset import CocoSegmentationDataset


dataset = CocoSegmentationDataset(
    img_dir="dataset/train",
    ann_file="dataset/train/_annotations.coco.json"
)

loader = DataLoader(
    dataset,
    batch_size=2,
    shuffle=True,
    num_workers=0   # IMPORTANT for Windows
)

model = UNet()
optimizer = torch.optim.Adam(model.parameters(), lr=1e-4)
criterion = torch.nn.BCELoss()

for epoch in range(10):
    print(f"\nStarting Epoch {epoch+1}")
    for i, (img, mask, _) in enumerate(loader):
        print(f"  Processing batch {i+1}")
        optimizer.zero_grad()

        pred = model(img)
        loss = criterion(pred, mask)
        loss.backward()
        optimizer.step()

torch.save(model.state_dict(), "seg_model.pth")
print("Dataset size:", len(dataset))
