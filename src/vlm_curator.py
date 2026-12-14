"""
Step 3: Multimodal VLM Image Curation & Zero-Leakage Partitioning
Validates image integrity, classifies clinical vs. non-clinical figures via
Gemini or Ollama VLMs, extracts structured JSON descriptions without disease
label leakage, and separates query-eligible photos from microscopy references.
"""

import os
import re
import json
import time
import base64
import requests
from io import BytesIO
from PIL import Image

QUERY_ELIGIBLE_CATEGORIES = {"clinical_photo", "medical_imaging"}
REFERENCE_ONLY_CATEGORIES = {"microscopy"}
ALL_VALID_CLINICAL_CATEGORIES = QUERY_ELIGIBLE_CATEGORIES | REFERENCE_ONLY_CATEGORIES

EXTRACTION_PROMPT = (
    "You are curating images for a medical dataset. The image is one figure from a published human case report.\n\n"
    "TASK 1 - choose exactly ONE category:\n"
    "- clinical_photo: photograph of a patient's skin or body part, a wound or lesion, or of a removed specimen or object\n"
    "- microscopy: microscope image of tissue, smear, scraping, culture or an organism (any stain)\n"
    "- medical_imaging: X-ray, CT, MRI, ultrasound, dermoscopy, endoscopy or other clinical imaging\n"
    "- chart_or_graph: plot, bar chart, line graph, trend of laboratory values\n"
    "- diagram_or_schematic: flowchart, timeline, family tree, life-cycle drawing, map, illustration, molecular structure\n"
    "- text_or_table: image that is mostly text, a table or a form\n"
    "- other_non_clinical: anything else that is not derived from a patient\n"
    "A multi-panel figure counts as clinical if ANY panel is patient-derived. "
    "If you are unsure between a clinical and a non-clinical category, choose the clinical one.\n\n"
    "TASK 2 - describe only what is physically visible. NEVER name any disease, infection, syndrome, parasite, "
    "insect, mite, worm, fungus, bacterium, virus or other organism, and never state a diagnosis. "
    "If a detail is unclear, leave it out.\n\n"
    "Return ONLY a JSON object:\n"
    "{\n"
    '  "category": "<one category from Task 1>",\n'
    '  "modality": "<specific image modality, e.g., Dermatology clinical photography, Chest CT>",\n'
    '  "anatomical_site": "<body region, or specimen source for microscopy; short noun phrase>",\n'
    '  "visual_findings": "<one or two factual sentences: colour, shape, distribution, texture, stain, structures>",\n'
    '  "pertinent_features": ["<2 to 6 short lowercase descriptors>"]\n'
    "}\n"
    "For non-clinical categories you may leave all fields except category empty."
)


class QuotaExhaustedStop(Exception):
    """Raised when all configured VLM models hit daily/session quota limits."""
    pass


def save_json_atomic(path: str, data: dict) -> None:
    """Write JSON atomically via temp file replacement to prevent corruption on crash."""
    tmp = path + ".tmp"
    with open(tmp, "w", encoding="utf-8") as f:
        json.dump(data, f, indent=2, ensure_ascii=False)
    os.replace(tmp, path)


def is_image_corrupted(filepath: str) -> bool:
    """Verify image file integrity without loading full pixel data into memory."""
    try:
        with Image.open(filepath) as img:
            img.verify()
        return False
    except Exception:
        return True


def get_optimized_image(filepath: str, max_size: int = 1024) -> Image.Image:
    """Convert image to RGB and downscale to max_size to fit GPU VRAM / API limits."""
    img = Image.open(filepath).convert("RGB")
    img.thumbnail((max_size, max_size), Image.Resampling.LANCZOS)
    return img


def pil_to_base64(img: Image.Image) -> str:
    """Encode a PIL Image as a Base64 JPEG string for Ollama VLM inference."""
    buf = BytesIO()
    img.save(buf, format="JPEG", quality=85)
    return base64.b64encode(buf.getvalue()).decode("utf-8")


def run_ollama_vlm_inference(
    img_pil: Image.Image,
    model: str = "llama3.2-vision",
    ollama_url: str = "http://localhost:11434/api/generate",
    retries: int = 2,
) -> dict | None:
    """Run local/Colab Ollama VLM inference with JSON structured output."""
    payload = {
        "model": model,
        "prompt": EXTRACTION_PROMPT,
        "images": [pil_to_base64(img_pil)],
        "stream": False,
        "format": "json",
        "options": {"temperature": 0.1},
    }
    for attempt in range(1, retries + 1):
        try:
            r = requests.post(ollama_url, json=payload, timeout=120)
            r.raise_for_status()
            raw_txt = r.json().get("response", "").strip()
            if raw_txt:
                return json.loads(raw_txt)
        except Exception:
            time.sleep(2 * attempt)
    return None
