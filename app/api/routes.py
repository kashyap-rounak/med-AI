"""Local chest X-ray API. Never fall back from a bad upload to a sample."""

from fastapi import FastAPI, UploadFile, File, Form, HTTPException
from pydicom.errors import InvalidDicomError
from app.config import settings
from app.api.schemas import AnalyzeResponse
from src.ingestion.image_loader import ImageLoader
from src.ingestion.sample import sample
from src.models.grounding import profile
from src.reasoning.multimodal_reasoner import MultimodalReasoner

app = FastAPI(title="MedSight AI API", version=settings.APP_VERSION)
reasoner = MultimodalReasoner()


@app.get("/api/health")
def health():
    return dict(
        status="healthy",
        app=settings.APP_NAME,
        version=settings.APP_VERSION,
        device="cpu",
        mode="cxr-research",
    )


@app.get("/api/config")
def get_config():
    thresholds = {name: row["cutoff"] for name, row in profile()["labels"].items()}
    return dict(
        mode="cxr-research",
        model_device="cpu",
        visual_threshold=thresholds,
        text_threshold=None,
        enable_hallucination_gate=True,
        enable_ct=False,
        classifier="DenseNet121 CheXpert",
        segmenter="ChestX-Det PSPNet",
    )


@app.post("/api/analyze", response_model=AnalyzeResponse)
def analyze_case_api(
    clinical_notes: str = Form(""),
    patient_id: str = Form("LOCAL"),
    patient_age: int | None = Form(None),
    patient_sex: str | None = Form(None),
    file: UploadFile | None = File(None),
):
    try:
        image = (
            ImageLoader.load_from_bytes(file.file.read(), file.filename)[0]
            if file
            else sample()
        )
    except (
        InvalidDicomError,
        ValueError,
        OSError,
        RuntimeError,
        AttributeError,
    ) as error:
        raise HTTPException(
            422, "Cannot decode frontal radiograph or example"
        ) from error
    try:
        result = reasoner.analyze_case(
            image,
            clinical_notes,
            dict(patient_id=patient_id, age=patient_age, sex=patient_sex),
        )
    except (OSError, RuntimeError, ValueError) as error:
        raise HTTPException(
            503, "Check image, local model weights and calibration profile"
        ) from error
    result["image_source"] = "uploaded" if file else "ChestMNIST validation example 0"
    result["anatomy_pixels"] = {
        k: int(v.sum()) for k, v in result.pop("anatomy").items()
    }
    for item in result["findings"] + result["rejected_findings"]:
        item["activation_map"] = item.pop("heatmap").tolist()
    return result
