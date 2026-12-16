import cv2
import numpy as np
from skimage.feature import local_binary_pattern, hog, graycomatrix, graycoprops


class FeatureExtractor:
    """Converts a leaf image (BGR numpy array) into numeric feature vectors.

    Feature groups (improved set):
      color  - HSV histogram (16 bins x 3 channels = 48)
      stats  - mean/std of each HSV and Lab channel (12)
      ratios - fraction of green / yellow-orange / brown / dark pixels (4)
      lbp    - multi-scale uniform Local Binary Patterns (54)
      glcm   - gray-level co-occurrence texture properties (10)
      hog    - coarse Histogram of Oriented Gradients (324)
    """

    ALL_GROUPS = ["color", "stats", "ratios", "lbp", "glcm", "hog"]

    def __init__(self, size=256):
        self.size = size

    # ---------- preprocessing ----------
    def preprocess(self, img_bgr):
        """Resize, denoise slightly, and return HSV, Lab and gray versions."""
        img = cv2.resize(img_bgr, (self.size, self.size))
        img = cv2.GaussianBlur(img, (3, 3), 0)
        hsv = cv2.cvtColor(img, cv2.COLOR_BGR2HSV)
        lab = cv2.cvtColor(img, cv2.COLOR_BGR2LAB)
        gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
        return hsv, lab, gray

    # ---------- feature groups ----------
    def color_histogram(self, hsv, bins=16):
        parts = []
        for ch, upper in zip(range(3), [180, 256, 256]):
            h = cv2.calcHist([hsv], [ch], None, [bins], [0, upper]).flatten()
            parts.append(h / h.sum())
        return np.concatenate(parts)

    def color_stats(self, hsv, lab):
        vals = []
        for im in (hsv, lab):
            for ch in range(3):
                vals += [im[:, :, ch].mean() / 255.0, im[:, :, ch].std() / 255.0]
        return np.array(vals)

    def lesion_ratios(self, hsv):
        def frac(lo, hi):
            return (cv2.inRange(hsv, np.array(lo), np.array(hi)) > 0).mean()
        return np.array([
            frac((35, 40, 40), (85, 255, 255)),    # green
            frac((10, 80, 100), (35, 255, 255)),   # yellow / orange (rust-like)
            frac((0, 60, 20), (25, 255, 100)),     # brown / dark (scab-like)
            frac((0, 0, 0), (180, 255, 60)),       # very dark
        ])

    def lbp_features(self, gray):
        parts = []
        for P, R in [(8, 1), (16, 2), (24, 3)]:
            lbp = local_binary_pattern(gray, P, R, method="uniform")
            hist, _ = np.histogram(lbp, bins=P + 2, range=(0, P + 2))
            parts.append(hist / hist.sum())
        return np.concatenate(parts)

    def glcm_features(self, gray):
        g32 = (gray // 8).astype(np.uint8)
        glcm = graycomatrix(g32, distances=[1, 3],
                            angles=[0, np.pi / 4, np.pi / 2, 3 * np.pi / 4],
                            levels=32, symmetric=True, normed=True)
        props = ["contrast", "dissimilarity", "homogeneity", "energy", "correlation"]
        return np.concatenate([graycoprops(glcm, p).mean(axis=1) for p in props])

    def hog_features(self, gray):
        small = cv2.resize(gray, (64, 64))
        return hog(small, orientations=9, pixels_per_cell=(16, 16),
                   cells_per_block=(2, 2), block_norm="L2-Hys")

    # ---------- public API ----------
    def extract_groups(self, img_bgr):
        """Return a dict {group_name: feature array}."""
        hsv, lab, gray = self.preprocess(img_bgr)
        return {
            "color": self.color_histogram(hsv),
            "stats": self.color_stats(hsv, lab),
            "ratios": self.lesion_ratios(hsv),
            "lbp": self.lbp_features(gray),
            "glcm": self.glcm_features(gray),
            "hog": self.hog_features(gray),
        }

    def vector(self, img_bgr, groups):
        """One flat feature vector made of the chosen groups."""
        g = self.extract_groups(img_bgr)
        return np.concatenate([g[name] for name in groups])

    def baseline_vector(self, img_bgr):
        """First-attempt (v1) features: 128px, HSV hist(32 bins), LBP(P=8), full HOG."""
        img = cv2.GaussianBlur(cv2.resize(img_bgr, (128, 128)), (3, 3), 0)
        hsv = cv2.cvtColor(img, cv2.COLOR_BGR2HSV)
        gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
        color = []
        for ch, upper in zip(range(3), [180, 256, 256]):
            h = cv2.calcHist([hsv], [ch], None, [32], [0, upper]).flatten()
            color.append(h / h.sum())
        lbp = local_binary_pattern(gray, 8, 1, method="uniform")
        lh, _ = np.histogram(lbp, bins=10, range=(0, 10))
        hg = hog(gray, orientations=9, pixels_per_cell=(16, 16),
                 cells_per_block=(2, 2), block_norm="L2-Hys")
        return np.concatenate(color + [lh / lh.sum(), hg])
