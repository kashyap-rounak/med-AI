"""Local CXR research workflow. Text and citations never promote an image score."""

from src.models.grounding import GroundingEngine, benchmark_warnings
from src.models.segmentation import MedicalSegmentationEngine
from src.safety.evidence_validator import EvidenceValidator
from src.reasoning.literature import explain


class MultimodalReasoner:
    def __init__(self):
        self.grounding_engine = GroundingEngine()
        self.segmentation_engine = MedicalSegmentationEngine()

    def analyze_case(
        self, image, clinical_notes="", patient_metadata=None, custom_candidates=None
    ):
        candidates = list(self.grounding_engine.classify(image))
        masks = self.segmentation_engine.segment(image)
        supported, rejected = [], []
        for f in candidates:
            name = f["finding"]
            if custom_candidates and name not in custom_candidates:
                continue
            note = EvidenceValidator.validate_text_support(name, clinical_notes)
            flagged = f["visual_support"]
            message, source = explain(name, note["assertion"], flagged)
            f.update(
                status="SUPPORTED" if flagged else "REJECTED",
                confidence_percentage=round(100 * f["confidence"]),
                confidence_level="REVIEW" if flagged else "BELOW THRESHOLD",
                text_support=note["supported"],
                text_score=note["score"],
                assertion=note["assertion"],
                evidence_type="image_and_notes"
                if flagged and note["supported"]
                else "image"
                if flagged
                else "none",
                bbox=[],
                segmentation_available=any(m.any() for m in masks.values()),
                doctor_recommendation=message,
                reference=source,
            )
            (supported if flagged else rejected).append(f)
        total = len(supported) + len(rejected)
        return dict(
            case_id=(patient_metadata or {}).get("patient_id", "ANONYMOUS_CASE"),
            anatomy=masks,
            findings=supported,
            rejected_findings=rejected,
            total_candidates=total,
            suppressed_count=len(rejected),
            hallucination_gate_active=True,
            safety_status="RESEARCH_ONLY",
            overall_summary=f"{len(supported)} of {total} labels met exploratory image review thresholds. Clinical validation is pending. {benchmark_warnings()}",
        )
