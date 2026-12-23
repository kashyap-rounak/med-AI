import numpy as np
import pytest
import torch
from src.safety.evidence_validator import EvidenceValidator
from src.reasoning.literature import retrieve, explain
from src.ingestion.sample import sample
from src.models.cxr import model, prepare, predict, LABELS


@pytest.mark.parametrize(
    "label,note,expected",
    [
        ("Pneumothorax", "No pneumothorax.", "negated"),
        ("Pneumothorax", "No effusion or pneumothorax.", "negated"),
        ("Pneumothorax", "Pneumothorax is absent.", "negated"),
        ("Pneumothorax", "Cannot exclude pneumothorax.", "uncertain"),
        ("Pneumothorax", "Pneumothorax cannot be excluded.", "uncertain"),
        ("Pneumothorax", "History of pneumothorax.", "uncertain"),
        ("Effusion", "No pneumothorax but pleural effusion present.", "affirmed"),
        ("Effusion", "Cough and dyspnea.", "unmentioned"),
        ("Pneumonia", "No pneumonia. Pneumonia present.", "conflicting"),
        ("Edema", "No pulmonary edema.", "negated"),
        ("Edema", "Lower extremity pitting edema.", "unmentioned"),
        ("Effusion", "Pericardial effusion.", "unmentioned"),
        ("Pneumonia", "Pneumonia?", "uncertain"),
    ],
)
def test_assertions(label, note, expected):
    result = EvidenceValidator.validate_text_support(label, note)
    assert result["assertion"] == expected
    assert result["supported"] == (expected == "affirmed")


def test_citations():
    for label in LABELS:
        text, ref = explain(label, "negated", True)
        assert ref["url"].startswith("https://")
        assert ref["summary"] in text and "discrepancy" in text
    assert retrieve("unknown") is None


def test_real_cam_and_image_dependence():
    net = model()
    batch = torch.stack([prepare(sample(i)) for i in (0, 1)])
    logits, cams = predict(batch, True)
    idx = [net.targets.index(name) for name in LABELS]
    bias = net.classifier.bias.detach().numpy()[idx]
    np.testing.assert_allclose(cams.mean((2, 3)) + bias, logits, atol=1e-5)
    assert not np.allclose(logits[0], logits[1])
    assert not np.allclose(cams[0], cams[1])


def test_literature_generation_uses_only_public_passage():
    from types import SimpleNamespace
    from src.reasoning.rag import literature_brief

    def generate_content(**kw):
        assert retrieve("Effusion")["summary"] in kw["contents"]
        return SimpleNamespace(text="Reference summary")

    client = SimpleNamespace(models=SimpleNamespace(generate_content=generate_content))
    text, source = literature_brief("Effusion", client)
    assert text == "Reference summary" and source == retrieve("Effusion")
    with pytest.raises(ValueError):
        literature_brief("unindexed patient input", client)
