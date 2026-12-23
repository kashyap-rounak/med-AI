"""Local retrieval and constrained generation. Only indexed, cited statements enter reports."""

from functools import lru_cache
from sklearn.feature_extraction.text import TfidfVectorizer

GLOSSARY = (
    "Fleischner Society glossary (2024)",
    "https://pmc.ncbi.nlm.nih.gov/articles/PMC10902601/",
)
CARDIAC = ("Clinical Methods, chapter 34", "https://www.ncbi.nlm.nih.gov/books/NBK355/")
PASSAGES = [
    ("Atelectasis", "Assess the opacity for accompanying volume loss.", GLOSSARY),
    (
        "Cardiomegaly",
        "Check projection and inspiration when assessing apparent heart size.",
        CARDIAC,
    ),
    ("Effusion", "Pleural effusion refers to fluid in the pleural space.", GLOSSARY),
    (
        "Pneumonia",
        "An opacity can accompany pneumonia. Correlate the pattern with clinical information.",
        GLOSSARY,
    ),
    (
        "Pneumothorax",
        "Look for a visceral pleural line and air in the pleural space.",
        GLOSSARY,
    ),
    (
        "Consolidation",
        "Consolidation describes airspace replacement by fluid or other material. The cause requires separate assessment.",
        GLOSSARY,
    ),
    (
        "Edema",
        "Pulmonary edema can have an asymmetric appearance with underlying lung disease.",
        CARDIAC,
    ),
]


@lru_cache
def index():
    vectorizer = TfidfVectorizer(stop_words="english")
    matrix = vectorizer.fit_transform(
        [f"{name} {name} {summary}" for name, summary, _ in PASSAGES]
    )
    return vectorizer, matrix


def retrieve(query):
    v, m = index()
    ranks = (m @ v.transform([query]).T).toarray().ravel()
    i = int(ranks.argmax())
    if ranks[i] <= 0 or PASSAGES[i][0].lower() != query.lower():
        return None
    _, summary, (title, url) = PASSAGES[i]
    return dict(summary=summary, title=title, url=url)


def explain(label, assertion, flagged):
    source = retrieve(label)
    disposition = "Above review threshold" if flagged else "Below review threshold"
    text = f"{label} — {disposition}. Note assertion is {assertion}."
    if flagged and assertion in ("negated", "conflicting"):
        text += " Review the discrepancy with the notes."
    if source:
        text += " Background reference only. " + source["summary"]
    return text, source
