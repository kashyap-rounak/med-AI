"""Optional literature-only generation. Never send case images, notes or metadata."""

import os
from dotenv import load_dotenv
from src.reasoning.literature import retrieve


def literature_brief(label, client=None):
    source = retrieve(label)
    if not source:
        raise ValueError("No matching reference")
    load_dotenv()
    if client is None:
        from google import genai

        key = os.getenv("GEMINI_API_KEY")
        if not key:
            raise ValueError(
                "Optional Gemini explanation requires a GEMINI_API_KEY in .env"
            )
        client = genai.Client(api_key=key)
    prompt = (
        "Summarize only the following reference passage in one plain-language sentence. "
        "Do not infer a diagnosis, patient facts or treatment. If insufficient, return UNKNOWN.\n"
        + source["title"]
        + "\n"
        + source["summary"]
    )
    response = client.models.generate_content(
        model=os.getenv("GEMINI_MODEL", "gemini-2.5-flash"),
        contents=prompt,
        config={"temperature": 0, "max_output_tokens": 512},
    )
    text = (response.text or "").strip()
    if not text or "UNKNOWN" in text.upper():
        raise ValueError("Insufficient reference context.")
    return text, source
