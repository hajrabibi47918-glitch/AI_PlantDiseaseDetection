import json
import joblib
import numpy as np
from src.feature_extractor import FeatureExtractor


class DiseasePredictor:
    """Loads a saved model and predicts the disease for one leaf image."""

    def __init__(self, model_path, config_path):
        self.model = joblib.load(model_path)
        with open(config_path) as f:
            cfg = json.load(f)
        self.groups = cfg["feature_groups"]
        self.extractor = FeatureExtractor(size=cfg.get("image_size", 256))

    def predict(self, img_bgr):
        x = self.extractor.vector(img_bgr, self.groups).reshape(1, -1)
        probs = self.model.predict_proba(x)[0]
        classes = list(self.model.classes_)
        best = int(np.argmax(probs))
        return {"label": classes[best],
                "confidence": float(probs[best]),
                "probabilities": {c: float(p) for c, p in zip(classes, probs)}}
