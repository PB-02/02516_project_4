"""Shared pieces for the R-CNN style detector: model and crops."""

import os
import sys

import cv2
import numpy as np
import torch
import torch.nn as nn
import torchvision

sys.path.insert(0, os.path.dirname(__file__))

CROP_SIZE = 224
MIN_PROPOSAL_SIDE = 4
IMAGENET_MEAN = torch.tensor([0.485, 0.456, 0.406]).view(1, 3, 1, 1) * 255
IMAGENET_STD = torch.tensor([0.229, 0.224, 0.225]).view(1, 3, 1, 1) * 255


def load_images(df):
    """Read all images of a split into memory as RGB uint8 arrays (dataset is ~300 MB in total)."""
    return {r.filename: cv2.cvtColor(cv2.imread(r.image_path), cv2.COLOR_BGR2RGB) for r in df.itertuples()}


def crop_box(image, box, size=CROP_SIZE):
    """Crop a proposal and resize (warp) it to a size x size patch, as in the lecture."""
    H, W = image.shape[:2]
    x1, y1, x2, y2 = [float(v) for v in box]
    x1, x2 = int(max(0, np.floor(x1))), int(min(W, np.ceil(x2)))
    y1, y2 = int(max(0, np.floor(y1))), int(min(H, np.ceil(y2)))
    x2, y2 = max(x2, x1 + 1), max(y2, y1 + 1)
    return cv2.resize(image[y1:y2, x1:x2], (size, size), interpolation=cv2.INTER_LINEAR)


class ProposalClassifier(nn.Module):
    """ImageNet-pretrained ResNet-50 whose last layer is replaced by an (N+1)-way classifier."""

    def __init__(self, num_classes=2, pretrained=True):
        super().__init__()
        weights = torchvision.models.ResNet50_Weights.IMAGENET1K_V2 if pretrained else None
        self.net = torchvision.models.resnet50(weights=weights)
        self.net.fc = nn.Linear(self.net.fc.in_features, num_classes)

    def forward(self, x):
        return self.net(x)


def to_input(batch_uint8, device):
    """(B, H, W, 3) uint8 tensor -> normalised float (B, 3, H, W) on device."""
    x = batch_uint8.to(device, non_blocking=True).permute(0, 3, 1, 2).float()
    return (x - IMAGENET_MEAN.to(device)) / IMAGENET_STD.to(device)


@torch.no_grad()
def predict_crops(model, crops_loader, device):
    """Returns the pothole probability (softmax) for every crop in the loader."""
    model.eval()
    probs = []
    for batch in crops_loader:
        x = batch[0] if isinstance(batch, (list, tuple)) else batch
        with torch.autocast("cuda", dtype=torch.float16, enabled=device.type == "cuda"):
            logits = model(to_input(x, device))
        probs.append(torch.softmax(logits.float(), 1)[:, 1].cpu())
    return torch.cat(probs).numpy()
