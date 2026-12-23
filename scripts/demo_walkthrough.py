"""Run with python -m scripts.demo_walkthrough."""

from src.ingestion.sample import sample
from src.reasoning.multimodal_reasoner import MultimodalReasoner
from src.reporting.report_generator import ReportGenerator

if __name__ == "__main__":
    result = MultimodalReasoner().analyze_case(
        sample(), "No pneumothorax.", {"patient_id": "ChestMNIST-val-0"}
    )
    print(ReportGenerator.generate_clinical_report(result))
