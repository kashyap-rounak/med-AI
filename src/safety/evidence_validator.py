"""Conservative clause-level assertion matching. No symptom-to-disease inference."""

import re

ALIASES = {
    "cardiomegaly": r"cardiomegaly|enlarged heart|cardiac enlargement",
    "effusion": r"(?:pleural )?effusions?",
    "edema": r"(?:pulmonary )?(?:edema|oedema)",
    "pneumothorax": r"pneumothora(?:x|ces)|ptx",
    "atelectasis": r"atelectasis|atelectatic changes?",
    "consolidation": r"consolidations?",
    "pneumonia": r"pneumonia",
}
SPLIT = re.compile(r"[.;!\n]|(?<=\?)|\b(?:but|however|yet|although|whereas)\b")
NEG = re.compile(
    r"\b(?:no|without|negative for|denies|absent|neither|absence of|free of|resolved|excluded|unlikely|ruled out|not)\b"
)
UNCERTAIN = re.compile(
    r"\b(?:cannot|can.t|could not|not excluded|possible|possibly|suggests?|suspect\w*|evaluate for|concern for|rule out|r/o|questionable|may|might|history of|prior|previous|family history|versus|vs)\b"
)


class EvidenceValidator:
    @staticmethod
    def validate_text_support(finding, clinical_notes):
        key = finding.lower().replace("pleural effusion", "effusion")
        pattern = re.compile(r"\b(?:" + ALIASES.get(key, re.escape(key)) + r")\b")
        assertions = set()
        for clause in SPLIT.split((clinical_notes or "").lower()):
            for match in pattern.finditer(clause):
                before = clause[: match.start()]
                if key == "edema" and re.search(
                    r"\b(?:pitting|extremity|peripheral|pedal|leg|ankle)\s*$", before
                ):
                    continue
                if key == "effusion" and re.search(
                    r"\b(?:pericardial|joint|knee)\s*$", before
                ):
                    continue
                after = re.split(r",|\band\b|\bor\b", clause[match.end() :])[0]
                scope = before + " " + after
                if UNCERTAIN.search(scope) or "?" in scope:
                    assertions.add("uncertain")
                elif NEG.search(scope):
                    assertions.add("negated")
                else:
                    assertions.add("affirmed")
        status = (
            "conflicting"
            if len(assertions) > 1
            else next(iter(assertions), "unmentioned")
        )
        yes = status == "affirmed"
        return dict(
            assertion=status,
            supported=yes,
            score=float(yes),
            span=key if yes else "",
            source="clinical_notes" if assertions else "none",
        )
