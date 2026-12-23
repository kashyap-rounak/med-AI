class EvidenceReport:
    @staticmethod
    def generate_evidence_chain_table(items):
        return [
            {
                "Finding": f["finding"],
                "Raw sigmoid": f["visual_score"],
                "Calibrated": f["confidence"],
                "Cutoff": f["threshold"],
                "Review": f["visual_support"],
                "Note": f["assertion"],
            }
            for f in items
        ]
