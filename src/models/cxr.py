"""Shared DenseNet inference, exact class activation maps and PSPNet anatomy."""

from pathlib import Path
from functools import lru_cache
import hashlib
import cv2
import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[2]
WEIGHTS = ROOT / "models_weights"
FILES = {
    "chex-densenet121-d121-tw-lr001-rot45-tr15-sc15-seed0-best.pt": "1a914ae802170187a4852e594708206c12468eeeefd66aa4e8e26141649d61a4",
    "pspnet_chestxray_best_model_4.pth": "019b167eac6b729fc1bb92bbbc185fc1730aaa65819f4e3fe718186cadc044fc",
}
# Label -> ChestMNIST column. Use only matching CheXpert targets.
LABELS = {
    "Atelectasis": 0,
    "Cardiomegaly": 1,
    "Effusion": 2,
    "Pneumonia": 6,
    "Pneumothorax": 7,
    "Consolidation": 8,
    "Edema": 9,
}
PROFILE = ROOT / "data" / "chest_metrics.json"


@lru_cache
def model(segment=False):
    import torchxrayvision as xrv

    torch.set_num_threads(min(4, torch.get_num_threads()))
    name = list(FILES)[int(segment)]
    with (WEIGHTS / name).open("rb") as f:
        if hashlib.file_digest(f, "sha256").hexdigest() != FILES[name]:
            raise ValueError("Invalid model file. Run python -m scripts.fetch_weights")
    if segment:
        return xrv.baseline_models.chestx_det.PSPNet(cache_dir=str(WEIGHTS)).eval()
    return xrv.models.DenseNet(weights="chex", cache_dir=str(WEIGHTS)).eval()


def prepare(image):
    gray = cv2.cvtColor(image, cv2.COLOR_RGB2GRAY) if image.ndim == 3 else image
    if gray.dtype != np.uint8 or gray.ndim != 2 or np.ptp(gray) == 0:
        raise ValueError("Expected a nonconstant 8-bit frontal chest radiograph")
    return (
        torch.from_numpy(
            cv2.resize(gray, (224, 224), interpolation=cv2.INTER_AREA)
        ).float()[None]
        / 255
        * 2048
        - 1024
    )


@torch.inference_mode()
def predict(batch, maps=False):
    net = model()
    features = net.features(batch).relu()
    idx = [net.targets.index(label) for label in LABELS]
    logits = net.classifier(features.mean((2, 3)))[:, idx]
    if not torch.isfinite(logits).all():
        raise ValueError("Nonfinite classifier output")
    if not maps:
        return logits.numpy()
    # Mean over pixels plus classifier bias recovers the logit exactly.
    cams = torch.einsum("kc,bchw->bkhw", net.classifier.weight[idx], features)
    return logits.numpy(), cams.numpy()


@torch.inference_mode()
def anatomy(image):
    gray = cv2.cvtColor(image, cv2.COLOR_RGB2GRAY) if image.ndim == 3 else image
    x = (
        torch.from_numpy(cv2.resize(gray, (512, 512))).float()[None, None] / 255 * 2048
        - 1024
    )
    net = model(True)
    out = net(x)[0]
    return {
        label: cv2.resize(
            (out[net.targets.index(label)] > 0).byte().numpy(),
            gray.shape[::-1],
            interpolation=cv2.INTER_NEAREST,
        ).astype(bool)
        for label in ("Left Lung", "Right Lung", "Heart")
    }
