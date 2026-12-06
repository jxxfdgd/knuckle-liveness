import base64
import io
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

WEIGHTS = Path(__file__).parent / "tpo_dinov2_final"   # LoRA + head saved by the notebook (step 6)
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


def open_rgb(image_bytes: bytes) -> Image.Image:
    return Image.open(io.BytesIO(image_bytes)).convert("RGB")


def inline_preview(img: Image.Image, max_side: int = 640) -> str:
    """Small JPEG as a data: URL. It travels with the page, so the browser needs no separate image request."""
    img = img.copy()
    img.thumbnail((max_side, max_side))
    buf = io.BytesIO()
    img.save(buf, format="JPEG", quality=85)
    return "data:image/jpeg;base64," + base64.b64encode(buf.getvalue()).decode()


@st.cache_data(max_entries=500, show_spinner=False)   # same image again (e.g. after moving the slider) -> no model re-run
def score(image_bytes: bytes) -> float:
    x = test_tf(image=np.array(open_rgb(image_bytes)))["image"].unsqueeze(0).to(DEVICE)
    with torch.no_grad():
        return model(x).softmax(1)[0, 1].item()

st.title("Knuckle liveness")
threshold = st.slider("Threshold: P(real) at or above this = real", 0.0, 1.0, 0.5, 0.01)

camera = st.camera_input("Take a photo")
uploads = st.file_uploader("...or upload images", type=["png", "jpg", "jpeg"], accept_multiple_files=True)
photos = ([camera] if camera else []) + uploads

if photos:
    with st.spinner(f"Scoring {len(photos)} image(s)..."):
        scores = [score(photo.getvalue()) for photo in photos]

    n_real = sum(p_real >= threshold for p_real in scores)
    st.write(f"**{n_real} real, {len(photos) - n_real} attack** out of {len(photos)}")

    COLS = 3
    for start in range(0, len(photos), COLS):            # one row of cards at a time, so rows line up
        for col, photo, p_real in zip(st.columns(COLS), photos[start:start + COLS], scores[start:start + COLS]):
            with col.container(border=True):
                if p_real >= threshold:
                    st.success(f"REAL   P(real) = {p_real:.3f}")
                else:
                    st.error(f"ATTACK   P(real) = {p_real:.3f}")
                st.image(inline_preview(open_rgb(photo.getvalue())), caption=photo.name)