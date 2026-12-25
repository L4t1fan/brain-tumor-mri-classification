"""
mri_pipeline.py — shared image-processing + feature-extraction code
Brain Tumor MRI classification (glioma / meningioma / notumor / pituitary)

Used by both the notebook (training/experiments) and app.py (demo).
"""
import os
import glob
import numpy as np
import cv2
from scipy.stats import skew, kurtosis
from skimage.feature import graycomatrix, graycoprops, local_binary_pattern, hog
from skimage.measure import regionprops, label, shannon_entropy

CLASSES = ["glioma", "meningioma", "notumor", "pituitary"]
IMG_SIZE = 256  # working resolution for classical pipeline


# ---------------------------------------------------------------- data
def list_images(root):
    """Return (paths, labels) for a folder laid out as root/<class>/*.jpg"""
    paths, labels = [], []
    for ci, c in enumerate(CLASSES):
        files = sorted(glob.glob(os.path.join(root, c, "*")))
        files = [f for f in files if f.lower().endswith((".jpg", ".jpeg", ".png"))]
        paths += files
        labels += [ci] * len(files)
    return np.array(paths), np.array(labels)


def load_gray(path_or_array, size=IMG_SIZE):
    """Load as 8-bit grayscale, resized to size x size."""
    if isinstance(path_or_array, str):
        img = cv2.imread(path_or_array, cv2.IMREAD_GRAYSCALE)
    else:
        img = path_or_array
        if img.ndim == 3:
            img = cv2.cvtColor(img, cv2.COLOR_RGB2GRAY)
    return cv2.resize(img, (size, size), interpolation=cv2.INTER_AREA)


def dhash(img, hash_size=16):
    """Difference hash, used to find near-duplicate images across splits."""
    small = cv2.resize(img, (hash_size + 1, hash_size), interpolation=cv2.INTER_AREA)
    bits = (small[:, 1:] > small[:, :-1]).flatten()
    return int("".join("1" if b else "0" for b in bits), 2)


# ---------------------------------------------------------------- noise (for filter experiments)
def add_gaussian_noise(img, sigma=15):
    noise = np.random.normal(0, sigma, img.shape)
    return np.clip(img.astype(np.float32) + noise, 0, 255).astype(np.uint8)


def add_salt_pepper(img, amount=0.03):
    out = img.copy()
    m = np.random.rand(*img.shape)
    out[m < amount / 2] = 0
    out[m > 1 - amount / 2] = 255
    return out


def psnr(a, b):
    mse = np.mean((a.astype(np.float64) - b.astype(np.float64)) ** 2)
    return 99.0 if mse == 0 else 10 * np.log10(255.0 ** 2 / mse)


# ---------------------------------------------------------------- pre-processing
def denoise(img, method="median", k=5):
    if method == "gaussian":
        return cv2.GaussianBlur(img, (k, k), 0)
    if method == "median":
        return cv2.medianBlur(img, k)
    return img


def contrast_stretch(img, low_pct=2, high_pct=98):
    lo, hi = np.percentile(img, (low_pct, high_pct))
    if hi <= lo:
        return img
    out = (img.astype(np.float32) - lo) * 255.0 / (hi - lo)
    return np.clip(out, 0, 255).astype(np.uint8)


def enhance(img, method="clahe"):
    if method == "histeq":
        return cv2.equalizeHist(img)
    if method == "clahe":
        return cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8)).apply(img)
    if method == "stretch":
        return contrast_stretch(img)
    return img


def preprocess(img, denoise_method="median", enhance_method="clahe"):
    """Full pre-processing: noise reduction -> enhancement.
    Pass None for either step to skip it (used in the ablation study)."""
    out = denoise(img, denoise_method) if denoise_method else img
    out = enhance(out, enhance_method) if enhance_method else out
    return out


# ---------------------------------------------------------------- segmentation (for shape features)
def brain_mask(img):
    """Otsu threshold + morphology -> largest connected component (the head/brain)."""
    _, th = cv2.threshold(img, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (7, 7))
    th = cv2.morphologyEx(th, cv2.MORPH_OPEN, kernel)
    th = cv2.morphologyEx(th, cv2.MORPH_CLOSE, kernel)
    lab = label(th > 0)
    if lab.max() == 0:
        return np.ones_like(img, dtype=bool)
    largest = np.argmax(np.bincount(lab.flat)[1:]) + 1
    return lab == largest


def bright_region_mask(img, bmask):
    """Candidate abnormal (hyper-intense) region inside the brain:
    pixels above mean + 1.5*std of the brain, cleaned with morphology."""
    vals = img[bmask]
    if vals.size == 0:
        return np.zeros_like(bmask)
    t = vals.mean() + 1.5 * vals.std()
    m = ((img > t) & bmask).astype(np.uint8)
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))
    m = cv2.morphologyEx(m, cv2.MORPH_OPEN, kernel)
    return m > 0


# ---------------------------------------------------------------- features
def glcm_features(img, levels=64):
    """Haralick-style texture: 6 GLCM properties x 3 distances (averaged over 4 angles)."""
    q = (img.astype(np.uint16) * levels // 256).astype(np.uint8)
    glcm = graycomatrix(q, distances=[1, 2, 4],
                        angles=[0, np.pi / 4, np.pi / 2, 3 * np.pi / 4],
                        levels=levels, symmetric=True, normed=True)
    props = ["contrast", "dissimilarity", "homogeneity", "energy", "correlation", "ASM"]
    return np.concatenate([graycoprops(glcm, p).mean(axis=1) for p in props])  # 18


def lbp_features(img):
    """Uniform LBP histograms at two scales (10 + 18 bins)."""
    feats = []
    for P, R in [(8, 1), (16, 2)]:
        lbp = local_binary_pattern(img, P, R, method="uniform")
        hist, _ = np.histogram(lbp, bins=P + 2, range=(0, P + 2), density=True)
        feats.append(hist)
    return np.concatenate(feats)  # 28


def intensity_features(img, bmask):
    v = img[bmask].astype(np.float64) if bmask.any() else img.ravel().astype(np.float64)
    return np.array([v.mean(), v.std(), skew(v), kurtosis(v),
                     shannon_entropy(img), np.percentile(v, 90)])  # 6


def shape_features(img):
    """Shape descriptors of the brain mask and of the brightest candidate region."""
    bmask = brain_mask(img)
    feats = []
    for m in (bmask, bright_region_mask(img, bmask)):
        m8 = m.astype(np.uint8)
        hu = cv2.HuMoments(cv2.moments(m8, binaryImage=True)).flatten()
        hu = -np.sign(hu) * np.log10(np.abs(hu) + 1e-30)  # log-scale Hu moments
        hu = np.clip(hu, -40, 40)
        props = regionprops(m8)
        if props:
            p = max(props, key=lambda r: r.area)
            geo = [p.area / m.size, p.eccentricity, p.solidity, p.extent,
                   p.perimeter / (np.sqrt(p.area) + 1e-6), len(props)]
        else:
            geo = [0, 0, 0, 0, 0, 0]
        feats.append(np.concatenate([hu, geo]))
    return np.concatenate(feats), bmask  # 26


def hog_features(img):
    small = cv2.resize(img, (128, 128), interpolation=cv2.INTER_AREA)
    return hog(small, orientations=9, pixels_per_cell=(16, 16),
               cells_per_block=(2, 2), feature_vector=True)  # 1764


FEATURE_GROUPS = ["glcm", "lbp", "intensity", "shape", "hog"]


def extract_features(img, groups=("glcm", "lbp", "intensity", "shape", "hog")):
    """Returns a dict {group_name: vector}. Concatenate the groups you want."""
    out = {}
    shp, bmask = shape_features(img)
    if "glcm" in groups:
        out["glcm"] = glcm_features(img)
    if "lbp" in groups:
        out["lbp"] = lbp_features(img)
    if "intensity" in groups:
        out["intensity"] = intensity_features(img, bmask)
    if "shape" in groups:
        out["shape"] = shp
    if "hog" in groups:
        out["hog"] = hog_features(img)
    return out


def process_one(path, denoise_method="median", enhance_method="clahe"):
    img = preprocess(load_gray(path), denoise_method, enhance_method)
    return extract_features(img)


def stack(feature_dicts, groups):
    """List of feature dicts -> 2D array using the chosen groups."""
    return np.stack([np.concatenate([d[g] for g in groups]) for d in feature_dicts])
