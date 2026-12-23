class ReportGenerator:
    @staticmethod
    def generate_clinical_report(result, modality="Frontal chest radiograph"):
        lines = [
            "MedSight AI | Research review only",
            str(result["case_id"]),
            modality,
            result["overall_summary"],
            "CheXpert DenseNet-121 | ChestMNIST sample calibration",
            "Scores may not transfer to other populations. Below-threshold results do not exclude disease.",
            "Class activation maps show contributions. PSPNet outlines anatomy only.",
            "References provide general background and are independent of the image.",
        ]
        for item in result["findings"] + result["rejected_findings"]:
            lines.extend(
                [
                    "",
                    item["doctor_recommendation"],
                    f"Raw {item['visual_score']:.4f} | Calibrated {item['confidence']:.4f} | Review cutoff {item['threshold']:.4f}",
                ]
            )
            source = item["reference"]
            if source:
                lines.append(source["title"] + " — " + source["url"])
        return "\n".join(lines)
