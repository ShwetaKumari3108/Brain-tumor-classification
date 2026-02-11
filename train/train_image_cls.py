import sys
import os
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

import torch
from torch.utils.data import DataLoader
from models.image_classification import ImageClassifier
from train.coco_dataset import CocoSegmentationDataset

dataset = CocoSegmentationDataset(
    img_dir="dataset/train",
    ann_file="dataset/train/_annotations.coco.json"
)

loader = DataLoader(
    dataset,
    batch_size=2,
    shuffle=True,
    num_workers=0
)

num_classes = len(dataset.coco.getCatIds())
print("Number of classes:", num_classes)

model = ImageClassifier(num_classes=num_classes)
optimizer = torch.optim.Adam(model.parameters(), lr=1e-4)
criterion = torch.nn.CrossEntropyLoss()

for epoch in range(5):
    print(f"\nStarting Epoch {epoch+1}")
    for i, (img, _, label) in enumerate(loader):
        optimizer.zero_grad()
        output = model(img)
        loss = criterion(output, label)
        loss.backward()
        optimizer.step()
        print(f"  Batch {i+1} | Loss: {loss.item():.4f}")

torch.save(model.state_dict(), "cls_model.pth")
print("\n✅ Classification training completed")
