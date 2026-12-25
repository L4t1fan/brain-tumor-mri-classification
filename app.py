"""
Brain Tumor MRI Classifier — demo web app
Run:  streamlit run app.py
Needs (from the notebook's mri_results.zip): mri_pipeline.py, models/classical.joblib,
models/cnn.pt, models/cnn_config.json
"""
import json
import os
import numpy as np
import cv2
import joblib
import streamlit as st
import mri_pipeline as P

st.set_page_config(page_title="Brain Tumor MRI Classifier", layout="wide")
st.title("Brain Tumor MRI Classifier")
st.caption("Course project for Digital Image Processing. Not a medical device. For educational use only.")


# ---------------------------------------------------------------- model loading
@st.cache_resource
def load_classical():
    path = "models/classical.joblib"
    return joblib.load(path) if os.path.exists(path) else None


@st.cache_resource
def load_cnn():
    if not os.path.exists("models/cnn.pt"):
        return None
    import torch, torch.nn as nn, torchvision
    m = torchvision.models.efficientnet_b0(weights=None)
    m.classifier[1] = nn.Linear(m.classifier[1].in_features, 4)
    m.load_state_dict(torch.load("models/cnn.pt", map_location="cpu"))
    m.eval()
    cfg = json.load(open("models/cnn_config.json")) if os.path.exists("models/cnn_config.json") else {}
    return m, cfg


def cnn_predict_with_cam(model, gray):
    """Softmax probabilities + Grad-CAM heatmap for the predicted class."""
    import torch
    from torchvision.transforms import v2 as T
    tf = T.Compose([T.ToImage(), T.ToDtype(torch.float32, scale=True), T.Resize((224, 224), antialias=True),
                    T.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225])])
    x = tf(np.stack([gray] * 3, -1)).unsqueeze(0)
    store = {}
    layer = model.features[-1]
    h1 = layer.register_forward_hook(lambda m, i, o: store.__setitem__("act", o))
    h2 = layer.register_full_backward_hook(lambda m, gi, go: store.__setitem__("grad", go[0]))
    x.requires_grad_(True)
    out = model(x)
    probs = torch.softmax(out, 1)[0].detach().numpy()
    cls = int(probs.argmax())
    model.zero_grad()
    out[0, cls].backward()
    h1.remove(); h2.remove()
    w = store["grad"].mean((2, 3), keepdim=True)
    cam = torch.relu((w * store["act"]).sum(1))[0]
    cam = (cam / (cam.max() + 1e-8)).detach().numpy()
    return probs, cv2.resize(cam, (224, 224))


def overlay(gray, cam):
    g = cv2.cvtColor(cv2.resize(gray, (224, 224)), cv2.COLOR_GRAY2RGB)
    heat = cv2.cvtColor(cv2.applyColorMap((cam * 255).astype(np.uint8), cv2.COLORMAP_JET), cv2.COLOR_BGR2RGB)
    return cv2.addWeighted(g, 0.6, heat, 0.4, 0)


# ---------------------------------------------------------------- sidebar
classical = load_classical()
cnn = load_cnn()
default_den = classical["denoise"] if classical else "median"
default_enh = classical["enhance"] if classical else "clahe"

st.sidebar.header("Pre-processing")
den_opts = ["none", "gaussian", "median"]
enh_opts = ["none", "histeq", "clahe", "stretch"]
den = st.sidebar.selectbox("Noise reduction", den_opts, index=den_opts.index(default_den or "none"))
enh = st.sidebar.selectbox("Enhancement", enh_opts, index=enh_opts.index(default_enh or "none"))
add_noise = st.sidebar.selectbox("Add synthetic noise (demo)", ["none", "salt & pepper", "gaussian"])
st.sidebar.caption("The models were trained with the default settings; changing them shows the effect but may lower accuracy.")
st.sidebar.markdown("---")
st.sidebar.write("Classical model:", classical["name"] if classical else "not found")
st.sidebar.write("CNN model:", "EfficientNet-B0" if cnn else "not found")

# ---------------------------------------------------------------- main
up = st.file_uploader("Upload a brain MRI slice (jpg / png)", type=["jpg", "jpeg", "png"])
if up is None:
    st.info("Upload an image to start. Test images from the dataset's Testing/ folder work well.")
    st.stop()

raw = cv2.imdecode(np.frombuffer(up.read(), np.uint8), cv2.IMREAD_GRAYSCALE)
img = P.load_gray(raw)
if add_noise == "salt & pepper":
    img = P.add_salt_pepper(img, 0.03)
elif add_noise == "gaussian":
    img = P.add_gaussian_noise(img, 15)

d = None if den == "none" else den
e = None if enh == "none" else enh
denoised = P.denoise(img, d) if d else img
enhanced = P.enhance(denoised, e) if e else denoised
bmask = P.brain_mask(enhanced)
region = P.bright_region_mask(enhanced, bmask)
seg = cv2.cvtColor(enhanced, cv2.COLOR_GRAY2RGB)
seg[region] = [255, 60, 60]
contours, _ = cv2.findContours(bmask.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
cv2.drawContours(seg, contours, -1, (60, 200, 60), 2)

st.subheader("1. Image-processing stages")
cols = st.columns(4)
for c, (title, im) in zip(cols, [("Input", img), (f"Noise reduction: {den}", denoised),
                                 (f"Enhancement: {enh}", enhanced), ("Segmentation (Otsu + morphology)", seg)]):
    c.image(im, caption=title, width="stretch")

st.subheader("2. Classification")
left, right = st.columns(2)

with left:
    st.markdown("**Handcrafted features + " + (classical["name"] if classical else "classifier") + "**")
    if classical:
        feats = P.extract_features(enhanced)
        x = np.concatenate([feats[g] for g in classical["groups"]])[None]
        model = classical["model"]
        if hasattr(model, "predict_proba"):
            probs = model.predict_proba(x)[0]
            st.metric("Prediction", P.CLASSES[int(probs.argmax())], f"{probs.max():.1%} confidence")
            st.bar_chart({"probability": dict(zip(P.CLASSES, probs.round(4)))})
        else:
            st.metric("Prediction", P.CLASSES[int(model.predict(x)[0])])
        with st.expander("Extracted feature values"):
            for g in classical["groups"]:
                v = feats[g]
                st.write(f"{g} ({len(v)} values):", np.round(v[:12], 4).tolist(), "..." if len(v) > 12 else "")
    else:
        st.warning("models/classical.joblib not found. Run the notebook and unzip mri_results.zip next to app.py.")

with right:
    st.markdown("**Fine-tuned EfficientNet-B0 (deep learning)**")
    if cnn:
        model, cfg = cnn
        cnn_in = P.preprocess(P.load_gray(raw), cfg.get("denoise"), cfg.get("enhance"))
        probs, cam = cnn_predict_with_cam(model, cnn_in)
        st.metric("Prediction", P.CLASSES[int(probs.argmax())], f"{probs.max():.1%} confidence")
        st.bar_chart({"probability": dict(zip(P.CLASSES, probs.round(4)))})
        st.image(overlay(cnn_in, cam), caption="Grad-CAM: regions that drove the CNN's decision", width=300)
    else:
        st.warning("models/cnn.pt not found. Run the notebook and unzip mri_results.zip next to app.py.")
