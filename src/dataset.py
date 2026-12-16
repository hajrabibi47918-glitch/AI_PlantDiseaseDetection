import cv2
import numpy as np
import pandas as pd
from tqdm import tqdm
from sklearn.model_selection import train_test_split


class DatasetLoader:
    """Reads the Plant Pathology 2020 labels and builds features for all images."""

    LABEL_COLUMNS = ["healthy", "multiple_diseases", "rust", "scab"]

    def __init__(self, csv_path, img_dir):
        self.img_dir = img_dir
        self.df = pd.read_csv(csv_path)
        self.df["label"] = self.df[self.LABEL_COLUMNS].idxmax(axis=1)

    def class_counts(self):
        return self.df["label"].value_counts()

    def extract_all(self, extractor):
        """Extract improved feature groups and baseline (v1) features for every image."""
        groups, baseline = {}, []
        for img_id in tqdm(self.df["image_id"]):
            img = cv2.imread(f"{self.img_dir}/{img_id}.jpg")
            if img is None:
                raise FileNotFoundError(f"Could not read image {img_id}")
            for name, values in extractor.extract_groups(img).items():
                groups.setdefault(name, []).append(values)
            baseline.append(extractor.baseline_vector(img))
        return {k: np.array(v) for k, v in groups.items()}, np.array(baseline)

    def subset_mask(self, classes):
        """Boolean mask selecting rows that belong to the given classes."""
        return self.df["label"].isin(classes).values

    @staticmethod
    def split_indices(y, seed=42):
        """Stratified 70% train / 15% validation / 15% test indices."""
        idx = np.arange(len(y))
        train, rest = train_test_split(idx, test_size=0.30, stratify=y, random_state=seed)
        val, test = train_test_split(rest, test_size=0.50, stratify=y[rest], random_state=seed)
        return train, val, test
