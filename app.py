from pathlib import Path
import albumentations as A
import numpy as np
import streamlit as st
import torch
import torch.nn as nn
import torch.nn.functional as F
from albumentations.pytorch import ToTensorV2
from peft import LoraConfig, inject_adapter_in_model
from PIL import Image

WEIGHTS = Path(__file__).parent / "dino_lora.pt"   # LoRA + head saved by the notebook (step 6)
IMG_SIZE = 448
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"

class DinoPAD(nn.Module):
    def __init__(self):
        super().__init__()
        # skip_validation: avoids GitHub's rate-limited API, which fails on shared cloud servers
        self.backbone = torch.hub.load("facebookresearch/dinov2", "dinov2_vits14", skip_validation=True)
        self.backbone.requires_grad_(False)
        lora = LoraConfig(r=8, lora_alpha=8, lora_dropout=0.4, target_modules=["qkv"])
        self.backbone = inject_adapter_in_model(lora, self.backbone)
        self.head = nn.Linear(384, 2)

    def forward(self, x):
        feats = F.normalize(self.backbone(x), dim=-1)
        return self.head(feats)

test_tf = A.Compose([
    A.Resize(IMG_SIZE, IMG_SIZE),
    A.Normalize((0.485, 0.456, 0.406), (0.229, 0.224, 0.225)),
    ToTensorV2(),
])


@st.cache_resource                       # load once, not on every click
def load_model():
    model = DinoPAD()
    missing, unexpected = model.load_state_dict(torch.load(WEIGHTS, map_location="cpu"), strict=False)
    assert not unexpected, f"file has keys the model doesn't: {unexpected[:5]}"
    return model.to(DEVICE).eval()


model = load_model()

st.title("Knuckle liveness")
threshold = st.slider("Threshold: P(real) at or above this = real", 0.0, 1.0, 0.5, 0.01)

camera = st.camera_input("Take a photo")
upload = st.file_uploader("...or upload an image", type=["png", "jpg", "jpeg"])
photo = camera or upload

if photo:
    img = Image.open(photo).convert("RGB")
    x = test_tf(image=np.array(img))["image"].unsqueeze(0).to(DEVICE)
    with torch.no_grad():
        p_real = model(x).softmax(1)[0, 1].item()

    if p_real >= threshold:
        st.success(f"REAL   P(real) = {p_real:.3f}")
    else:
        st.error(f"ATTACK   P(real) = {p_real:.3f}")
    st.image(img)