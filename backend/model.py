import torch
import torch.nn as nn
from torchvision import models, transforms
from PIL import Image
import numpy as np
import cv2
import os

LABELS = {
    0: "No DR",
    1: "Mild DR", 
    2: "Moderate DR",
    3: "Severe DR",
    4: "Proliferative DR"
}

SEVERITY = {
    0: "Normal — No treatment needed",
    1: "Low Risk — Monitor annually",
    2: "Moderate Risk — Ophthalmologist visit recommended",
    3: "High Risk — Urgent referral needed",
    4: "Critical — Immediate treatment required"
}

transform = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.ToTensor(),
    transforms.Normalize([0.485, 0.456, 0.406],
                         [0.229, 0.224, 0.225])
])

class DRModel(nn.Module):
    def __init__(self):
        super().__init__()
        self.base = models.efficientnet_b4(weights=None)
        in_feat = self.base.classifier[1].in_features
        self.base.classifier = nn.Sequential(
            nn.Dropout(0.4),
            nn.Linear(in_feat, 5)
        )
    def forward(self, x):
        return self.base(x)

def load_model(path="models/dr_model.pth"):
    model = DRModel()
    model.load_state_dict(torch.load(path, map_location="cpu"))
    model.eval()
    return model

def predict(model, image_path):
    img    = Image.open(image_path).convert("RGB")
    tensor = transform(img).unsqueeze(0)
    with torch.no_grad():
        out   = model(tensor)
        probs = torch.softmax(out, dim=1)[0]
        pred  = torch.argmax(probs).item()
        conf  = round(probs[pred].item() * 100, 2)
    return {
        "class_id":      pred,
        "label":         LABELS[pred],
        "severity":      SEVERITY[pred],
        "confidence":    conf,
        "probabilities": {
            LABELS[i]: round(probs[i].item() * 100, 2)
            for i in range(5)
        }
    }

def generate_gradcam(model, image_path):
    img    = Image.open(image_path).convert("RGB")
    tensor = transform(img).unsqueeze(0).requires_grad_(True)

    features, grads = [], []
    def fwd(m, i, o): features.append(o)
    def bwd(m, i, o): grads.append(o[0])

    layer = model.base.features[-1]
    layer.register_forward_hook(fwd)
    layer.register_full_backward_hook(bwd)

    out  = model(tensor)
    pred = out.argmax(dim=1)
    model.zero_grad()
    out[0, pred].backward()

    pooled = grads[0].mean(dim=[2, 3], keepdim=True)
    cam    = (features[0] * pooled).sum(dim=1).squeeze()
    cam    = torch.relu(cam).detach().numpy()
    cam    = (cam - cam.min()) / (cam.max() - cam.min() + 1e-8)
    cam    = cv2.resize(cam, (224, 224))

    orig    = np.array(img.resize((224, 224)))
    heatmap = cv2.applyColorMap(np.uint8(255 * cam), cv2.COLORMAP_JET)
    overlay = cv2.addWeighted(orig, 0.6, heatmap, 0.4, 0)

    out_path = image_path.rsplit(".", 1)[0] + "_gradcam.png"
    cv2.imwrite(out_path, cv2.cvtColor(overlay, cv2.COLOR_RGB2BGR))
    return out_path