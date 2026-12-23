"""Image-based classification and positive class activation maps."""

import json
import cv2
import numpy as np
from scipy.special import expit
from src.models.cxr import LABELS, FILES, PROFILE, predict, prepare


def profile():
    data = json.loads(PROFILE.read_text())
    if data["weights"] != next(iter(FILES.values())) or set(data["labels"]) != set(
        LABELS
    ):
        raise ValueError("Calibration profile does not match classifier")
    return data


def benchmark_warnings():
    return " ".join(
        f"{label} missed all {row['test_positive']} positive test images at this cutoff."
        for label, row in profile()["labels"].items()
        if row['sensitivity']==0 and row['test_positive']
    )


class GroundingEngine:
    def __init__(self, mode=None):
        self.mode = mode

    def classify(self, image):
        batch = prepare(image).unsqueeze(0)
        params = profile()["labels"]
        logits, cams = predict(batch, maps=True)
        for name, raw, cam in zip(LABELS, logits[0], cams[0]):
            row = params[name]
            score = float(expit(row["slope"] * float(raw) + row["intercept"]))
            positive = np.maximum(cam, 0)
            heat = positive / max(float(positive.max()), 1e-8)
            yield dict(
                finding=name,
                visual_score=float(expit(raw)),
                confidence=score,
                threshold=row["cutoff"],
                heatmap=heat,
                visual_support=score >= row["cutoff"],
            )

    def ground(self, image, finding_phrase):
        query = finding_phrase.lower()
        for item in self.classify(image):
            if item["finding"].lower() in query:
                return dict(
                    item,
                    score=item["visual_score"],
                    bbox=[],
                    heatmap=cv2.resize(item["heatmap"], image.shape[1::-1]),
                )
        raise ValueError("Unsupported chest finding")
