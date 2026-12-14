"""
Step 1: Canonical Case & PMCID Indexer
Reads cleaned disease JSON records, normalizes disease folder names across
13 target conditions, and flags multi-case PMCIDs and co-infection cases.
"""

import os
import re
import json
import zipfile
from collections import defaultdict


def normalize_disease_folder_name(name: str) -> str:
    """Standardize disease directory names across all 13 target diseases."""
    s = str(name or "").strip()
    mapping = {
        "hfmd": "HFMD",
        "miliary tb": "Miliary_TB",
        "miliary_tb": "Miliary_TB",
        "herpes zoster": "Herpes_Zoster",
        "herpes_zoster": "Herpes_Zoster",
        "scrub typhus": "Scrub_Typhus",
        "scrub_typhus": "Scrub_Typhus",
        "typhoid fever": "Typhoid_Fever",
        "typhoid_fever": "Typhoid_Fever",
    }
    low = s.lower()
    if low in mapping:
        return mapping[low]
    return "_".join(w.capitalize() for w in re.split(r"[\s_]+", s) if w)


def load_canonical_disease_records(zip_path: str, fallback_dir: str) -> dict:
    """Load canonical disease JSON records from a ZIP archive or directory."""
    disease_records = {}

    if os.path.exists(zip_path):
        with zipfile.ZipFile(zip_path, "r") as zf:
            json_members = [m for m in zf.namelist() if m.endswith("_rag_cleaned.json")]
            for member in sorted(json_members):
                records = json.loads(zf.read(member).decode("utf-8"))
                disease_key = normalize_disease_folder_name(
                    os.path.basename(member).replace("_rag_cleaned.json", "")
                )
                disease_records[disease_key] = records
    elif os.path.exists(fallback_dir):
        for fn in sorted(os.listdir(fallback_dir)):
            if fn.endswith(".json"):
                disease_key = normalize_disease_folder_name(
                    fn.replace("_rag_cleaned.json", "").replace(".json", "")
                )
                with open(os.path.join(fallback_dir, fn), "r", encoding="utf-8") as f:
                    disease_records[disease_key] = json.load(f)
    else:
        raise FileNotFoundError(f"Dataset not found at {zip_path} or {fallback_dir}")

    return disease_records


def build_case_and_image_index(canonical_by_disease: dict) -> tuple:
    """
    Build unique case_id index and expected <PMCID>_<filename> image mappings.
    Flags articles split into multiple cases (_01, _02) and patient co-infections.
    """
    case_index = {}
    pmcid_to_case_ids = defaultdict(list)
    expected_image_keys = {}

    for disease_key, records in canonical_by_disease.items():
        for rec in records:
            cid = str(rec.get("case_id", "")).strip()
            pmcid = str(
                rec.get("source", {}).get("pmcid")
                or rec.get("pmcid")
                or cid.split("_")[0]
            ).strip()
            if not cid:
                continue

            if cid not in case_index:
                case_index[cid] = {
                    "case_id": cid,
                    "pmcid": pmcid,
                    "pmid": str(rec.get("source", {}).get("pmid") or rec.get("pmid") or ""),
                    "diseases": [],
                    "patient": rec.get("patient", {}),
                    "declared_images": [],
                }

            if disease_key not in case_index[cid]["diseases"]:
                case_index[cid]["diseases"].append(disease_key)
            if cid not in pmcid_to_case_ids[pmcid]:
                pmcid_to_case_ids[pmcid].append(cid)

            for im in rec.get("images") or []:
                fn = str(im.get("file_name", "")).strip()
                if not fn:
                    continue
                std_key = f"{pmcid}_{fn}"
                img_entry = {
                    "std_key": std_key,
                    "image_id": im.get("image_id"),
                    "file_name": fn,
                    "caption": im.get("caption", ""),
                    "modality": im.get("modality"),
                    "anatomical_site": im.get("anatomical_site"),
                    "associated_case_id": im.get("associated_case_id") or cid,
                    "disease": disease_key,
                }
                case_index[cid]["declared_images"].append(img_entry)
                expected_image_keys.setdefault(std_key, []).append(img_entry)

    multi_case_pmcids = {p: cids for p, cids in pmcid_to_case_ids.items() if len(cids) > 1}
    coinfection_cases = {cid: info for cid, info in case_index.items() if len(info["diseases"]) > 1}

    return case_index, expected_image_keys, multi_case_pmcids, coinfection_cases
