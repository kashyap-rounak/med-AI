"""Run from repo root with python -m scripts.evaluate."""

import hashlib, json
import numpy as np
import cv2
import torch
import pyarrow.parquet as pq
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score, brier_score_loss, average_precision_score
from scipy.special import expit
from src.models.cxr import LABELS, FILES, PROFILE, prepare, predict
from scripts.chest_sample import DATA, REV


def score(split):
    table = pq.read_table(DATA / f"{split}.parquet")
    labels = np.array(table["label"].to_pylist())[:, list(LABELS.values())]
    scores, ids = [], set()
    for i in range(0, len(table), 16):
        batch = []
        for item in table["image"][i : i + 16].to_pylist():
            img = cv2.imdecode(np.frombuffer(item["bytes"], np.uint8), 0)
            ids.add(hashlib.sha256(img.tobytes()).digest())
            batch.append(prepare(img))
        scores.append(predict(torch.stack(batch)))
        if i % 160 == 0:
            print(split, i, flush=True)
    return np.vstack(scores), labels, ids


def evaluate():
    x, y, ids = score("validation")
    params = {}
    for i, label in enumerate(LABELS):
        fit = LogisticRegression(C=1).fit(x[:, [i]], y[:, i])
        a, b = float(fit.coef_[0, 0]), float(fit.intercept_[0])
        if a <= 0:
            raise ValueError(f"Nonpositive calibration slope for {label}")
        # Choose review threshold by validation F1, never using the test labels.
        from sklearn.metrics import precision_recall_curve

        p, r, t = precision_recall_curve(y[:, i], expit(a * x[:, i] + b))
        cutoff = t[np.argmax((2 * p * r / (p + r + 1e-12))[:-1])]
        params[label] = dict(
            slope=a,
            intercept=b,
            cutoff=float(cutoff),
            validation_positive=int(y[:, i].sum()),
        )
    z, w, other = score("test")
    if ids & other:
        raise ValueError("Overlapping image pixels across splits")
    for i, (label, row) in enumerate(params.items()):
        prob = expit(row["slope"] * z[:, i] + row["intercept"])
        positive = w[:, i] == 1
        flag = prob >= row["cutoff"]
        row.update(
            test_positive=int(positive.sum()),
            auc=float(roc_auc_score(positive, prob)),
            average_precision=float(average_precision_score(positive, prob)),
            brier_raw=float(brier_score_loss(positive, expit(z[:, i]))),
            brier=float(brier_score_loss(positive, prob)),
            sensitivity=float(flag[positive].mean()),
            specificity=float((~flag[~positive]).mean()),
        )
    result = dict(
        dataset="ChestMNIST 224",
        revision=REV,
        weights=list(FILES.values())[0],
        validation=len(y),
        test=len(w),
        pixel_overlap=0,
        labels=params,
    )
    temp = PROFILE.with_suffix(".tmp")
    temp.write_text(json.dumps(result, indent=2))
    temp.replace(PROFILE)
    print(result)


if __name__ == "__main__":
    evaluate()
