import streamlit as st
import torch
import torch.nn as nn
import torch.nn.functional as F
from torchvision.models import (
    efficientnet_b0, EfficientNet_B0_Weights,
    efficientnet_b2, EfficientNet_B2_Weights,
    efficientnet_b4, EfficientNet_B4_Weights,
    efficientnet_b5, EfficientNet_B5_Weights,
)
import numpy as np
from PIL import Image
import os

IMAGE_H = 128
IMAGE_W = 800
NUM_CLASSES = 4
CLASS_NAMES = [
    "Class 1 (Pitted/Scratches)",
    "Class 2 (Crazing/Inclusion)",
    "Class 3 (Patches)",
    "Class 4 (Rolled-in Scale)"
]
MODEL_PATH = "efficientnet_b4_best.pth"
VARIANT = "b4"

class ConvBlock(nn.Module):
    def __init__(self, i, o, drop=0.0):
        super().__init__()
        self.b = nn.Sequential(
            nn.Conv2d(i, o, 3, padding=1, bias=False),
            nn.BatchNorm2d(o),
            nn.ReLU(True),
            nn.Dropout2d(drop) if drop else nn.Identity(),
            nn.Conv2d(o, o, 3, padding=1, bias=False),
            nn.BatchNorm2d(o),
            nn.ReLU(True),
        )
    def forward(self, x):
        return self.b(x)

class EffUNet(nn.Module):
    TAPS = [1, 2, 3, 5, 8]
    def __init__(self, variant="b4", pretrained=True):
        super().__init__()
        fn, w = {
            "b0": (efficientnet_b0, EfficientNet_B0_Weights),
            "b2": (efficientnet_b2, EfficientNet_B2_Weights),
            "b4": (efficientnet_b4, EfficientNet_B4_Weights),
            "b5": (efficientnet_b5, EfficientNet_B5_Weights),
        }[variant]
        try:
            net = fn(weights=w.DEFAULT if pretrained else None)
        except Exception:
            net = fn(weights=None)
        self.enc = net.features
        self.enc.eval()
        with torch.no_grad():
            ch = [f.shape[1] for f in self._feats(torch.zeros(1, 3, IMAGE_H, IMAGE_W))]
        c1, c2, c3, c4, c5 = ch
        self.d4 = ConvBlock(c5 + c4, 256, 0.1)
        self.d3 = ConvBlock(256 + c3, 128, 0.05)
        self.d2 = ConvBlock(128 + c2, 64)
        self.d1 = ConvBlock(64 + c1, 32)
        self.seg = nn.Conv2d(32, NUM_CLASSES, 1)
        self.cls = nn.Sequential(
            nn.AdaptiveAvgPool2d(1),
            nn.Flatten(),
            nn.Dropout(0.3),
            nn.Linear(c5, NUM_CLASSES),
        )

    def _feats(self, x):
        out = []
        for i, m in enumerate(self.enc):
            x = m(x)
            if i in self.TAPS:
                out.append(x)
            if i == self.TAPS[-1]:
                break
        return out

    def forward(self, x):
        x = ((x - 0.45) / 0.225).repeat(1, 3, 1, 1)
        f1, f2, f3, f4, f5 = self._feats(x)
        up = lambda a, b: F.interpolate(a, size=b.shape[-2:], mode="bilinear", align_corners=False)
        z = self.d4(torch.cat([up(f5, f4), f4], 1))
        z = self.d3(torch.cat([up(z, f3), f3], 1))
        z = self.d2(torch.cat([up(z, f2), f2], 1))
        z = self.d1(torch.cat([up(z, f1), f1], 1))
        seg = F.interpolate(self.seg(z), size=(IMAGE_H, IMAGE_W), mode="bilinear", align_corners=False)
        return seg, self.cls(f5)

@st.cache_resource
def load_model():
    device = torch.device("cpu")
    model = EffUNet(variant=VARIANT, pretrained=not os.path.exists(MODEL_PATH)).to(device)
    if os.path.exists(MODEL_PATH):
        state = torch.load(MODEL_PATH, map_location=device)
        if isinstance(state, dict) and "model_state_dict" in state:
            model.load_state_dict(state["model_state_dict"])
        elif isinstance(state, dict) and "state_dict" in state:
            model.load_state_dict(state["state_dict"])
        else:
            model.load_state_dict(state)
    model.eval()
    return model

st.set_page_config(page_title="SurfaceGuardAI", layout="centered")
st.title("SurfaceGuardAI — Industrial Surface Defect Detection")
st.caption("IITM BS Degree DL-GenAI Project | Shelly Chatterjee (25F2000336)")

model = load_model()
uploaded = st.file_uploader("Upload a steel surface image", type=["jpg", "jpeg", "png"])

if uploaded is not None:
    pil_img = Image.open(uploaded).convert("L")
    st.image(pil_img, caption="Uploaded Surface Image", use_container_width=True)
    
    resized = pil_img.resize((IMAGE_W, IMAGE_H), Image.Resampling.BILINEAR)
    arr = np.array(resized, dtype=np.float32) / 255.0
    tensor_x = torch.from_numpy(arr).unsqueeze(0).unsqueeze(0)
    
    with torch.no_grad():
        seg_logits, cls_logits = model(tensor_x)
        cls_probs = torch.sigmoid(cls_logits).squeeze(0).numpy()
        seg_probs = torch.sigmoid(seg_logits).squeeze(0).numpy()
    
    st.subheader("Defect Classification Probabilities")
    for idx, prob in enumerate(cls_probs):
        st.write(f"**{CLASS_NAMES[idx]}:** {prob:.4f}")
        st.progress(float(min(max(prob, 0.0), 1.0)))
    
    st.subheader("Segmentation Mask Overlay")
    combined_mask = (seg_probs.max(axis=0) >= 0.5).astype(np.uint8) * 255
    mask_img = Image.fromarray(combined_mask).resize(pil_img.size, Image.Resampling.NEAREST)
    st.image(mask_img, caption="Predicted Defect Segmentation Mask", use_container_width=True)
