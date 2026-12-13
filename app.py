"""Knuckle liveness: two models side by side.

    DINOv2 · TPO at the end    tpo_end_dinov2.pt             (knuckles -> TPO, last epoch)         test EER 6.14%
    DINOv3 · TPO at the start  tpo_start_dinov3_epoch16.pt   (TPO -> knuckles, best val loss)      test EER 1.74%

Both files sit next to this app.py. Run:  streamlit run app.py
"""
import base64
import io
from pathlib import Path

import albumentations as A
import cv2
import numpy as np
import streamlit as st
import timm
import torch
import torch.nn as nn
import torch.nn.functional as F
from albumentations.pytorch import ToTensorV2
from PIL import Image

HERE = Path(__file__).parent
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
MEAN, STD = (0.485, 0.456, 0.406), (0.229, 0.224, 0.225)

# threshold = test-set EER threshold from the slides (APCER = BPCER there)
MODELS = {
    "DINOv2 · TPO at the end": dict(weights=HERE / "tpo_end_dinov2.pt", backbone="dinov2",
                                    img_size=336, threshold=0.5),
    "DINOv3 · TPO at the start": dict(weights=HERE / "tpo_start_dinov3_epoch16.pt", backbone="dinov3",
                                      img_size=384, threshold=0.5),
}


class DinoPAD(nn.Module):
    """DINO ViT-S -> L2-normalized CLS -> Linear(384, 2). Same names as the training notebooks (backbone., head.)."""
    def __init__(self, backbone):
        super().__init__()
        if backbone == "dinov2":
            # skip_validation: avoids GitHub's rate-limited API; pretrained=False: weights come from our checkpoint
            self.backbone = torch.hub.load("facebookresearch/dinov2", "dinov2_vits14", pretrained=False, skip_validation=True)
        else:
            self.backbone = timm.create_model("vit_small_patch16_dinov3.lvd1689m", pretrained=False,
                                              num_classes=0, global_pool="token", dynamic_img_size=True)
        self.head = nn.Linear(384, 2)

    def forward(self, x):
        return self.head(F.normalize(self.backbone(x), dim=-1))


def test_transform(backbone, img_size):
    if backbone == "dinov2":    # as in the TPO-at-the-end app: plain resize
        resize = [A.Resize(img_size, img_size)]
    else:                       # as in the TPO-at-the-start notebook: longest side -> img_size, black bars -> square
        resize = [A.LongestMaxSize(max_size=img_size),
                  A.PadIfNeeded(min_height=img_size, min_width=img_size, border_mode=cv2.BORDER_CONSTANT)]
    return A.Compose(resize + [A.Normalize(MEAN, STD), ToTensorV2()])


@st.cache_resource                       # load once, not on every click
def load_model(name):
    cfg = MODELS[name]
    model = DinoPAD(cfg["backbone"])
    model.load_state_dict(torch.load(cfg["weights"], map_location="cpu"))   # strict: every weight must match
    return model.to(DEVICE).eval(), test_transform(cfg["backbone"], cfg["img_size"])


def open_rgb(image_bytes: bytes) -> Image.Image:
    return Image.open(io.BytesIO(image_bytes)).convert("RGB")


def inline_preview(img: Image.Image, max_side: int = 640) -> str:
    """Small JPEG as a data: URL. It travels with the page, so the browser needs no separate image request."""
    img = img.copy()
    img.thumbnail((max_side, max_side))
    buf = io.BytesIO()
    img.save(buf, format="JPEG", quality=85)
    return "data:image/jpeg;base64," + base64.b64encode(buf.getvalue()).decode()


@st.cache_data(max_entries=1000, show_spinner=False)   # same image + model again -> no re-run
def score(name: str, image_bytes: bytes) -> float:
    model, tf = load_model(name)
    x = tf(image=np.array(open_rgb(image_bytes)))["image"].unsqueeze(0).to(DEVICE)
    with torch.no_grad():
        return model(x).softmax(1)[0, 1].item()


st.title("Knuckle liveness")

chosen = st.multiselect("Models", list(MODELS), default=list(MODELS))
thresholds = {}
for col, name in zip(st.columns(max(len(chosen), 1)), chosen):
    thresholds[name] = col.number_input(f"{name}: P(real) at or above this = real", 0.0, 1.0,
                                        MODELS[name]["threshold"], 0.001, format="%.4f")

camera = st.camera_input("Take a photo", resolution="1080p")
uploads = st.file_uploader("...or upload images", type=["png", "jpg", "jpeg"], accept_multiple_files=True)
photos = ([camera] if camera else []) + uploads

if photos and chosen:
    with st.spinner(f"Scoring {len(photos)} image(s) with {len(chosen)} model(s)..."):
        scores = {name: [score(name, photo.getvalue()) for photo in photos] for name in chosen}

    for name in chosen:
        n_real = sum(p >= thresholds[name] for p in scores[name])
        st.write(f"**{name}:** {n_real} real, {len(photos) - n_real} attack out of {len(photos)}")

    COLS = 3
    for start in range(0, len(photos), COLS):            # one row of cards at a time, so rows line up
        for col, i in zip(st.columns(COLS), range(start, min(start + COLS, len(photos)))):
            with col.container(border=True):
                for name in chosen:
                    p_real = scores[name][i]
                    verdict = "REAL" if p_real >= thresholds[name] else "ATTACK"
                    show = st.success if verdict == "REAL" else st.error
                    show(f"{verdict}   P(real) = {p_real:.4f}  \n{name}")
                st.image(inline_preview(open_rgb(photos[i].getvalue())), caption=photos[i].name)
