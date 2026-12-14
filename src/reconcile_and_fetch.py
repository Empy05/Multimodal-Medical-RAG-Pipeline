"""
Step 2: Image Reconciliation & Europe PMC Recovery
Matches declared case report figures against local archives and fetches
missing supplementary image archives from the Europe PMC RESTful API.
"""

import os
import re
import shutil
import requests

IMG_EXT = {".jpg", ".jpeg", ".png", ".gif", ".tif", ".tiff", ".bmp", ".webp"}


def index_local_image_archives(folders: list) -> dict:
    """Recursively index existing image files by exact and lowercase filenames."""
    file_index = {}
    for folder in folders:
        if not os.path.exists(folder):
            continue
        for root, _, files in os.walk(folder):
            for fn in files:
                full_path = os.path.join(root, fn)
                file_index.setdefault(fn, full_path)
                file_index.setdefault(fn.lower(), full_path)
    return file_index


def fetch_missing_from_europe_pmc(
    pmcid: str, target_entries: list, staging_dir: str, tmp_dir: str = "/tmp/smm_pmc"
) -> dict:
    """
    Download supplementary ZIP archive from Europe PMC for a given PMCID
    and extract matching clinical figure files into the staging directory.
    """
    url = (
        f"https://www.ebi.ac.uk/europepmc/webservices/rest/{pmcid}/"
        f"supplementaryFiles?includeInlineImage=true"
    )
    try:
        res = requests.get(url, timeout=120)
    except requests.RequestException:
        return {}

    if res.status_code != 200:
        return {}

    os.makedirs(tmp_dir, exist_ok=True)
    tzip = os.path.join(tmp_dir, f"{pmcid}.zip")
    tdir = os.path.join(tmp_dir, pmcid)

    with open(tzip, "wb") as f:
        f.write(res.content)

    try:
        shutil.unpack_archive(tzip, tdir, format="zip")
    except Exception:
        if os.path.exists(tzip):
            os.remove(tzip)
        return {}

    extracted_index = {}
    for root, _, fs in os.walk(tdir):
        for fn in fs:
            p = os.path.join(root, fn)
            stem, ext = os.path.splitext(fn.lower())
            extracted_index[fn.lower()] = p
            if ext in IMG_EXT:
                extracted_index.setdefault(stem, p)

    newly_matched = {}
    for entry in target_entries:
        fn = entry["file_name"]
        std_key = entry["std_key"]
        src = extracted_index.get(fn.lower()) or extracted_index.get(
            os.path.splitext(fn.lower())[0]
        )
        if src and os.path.splitext(src)[1].lower() in IMG_EXT:
            safe_key = re.sub(r"[^\w.\-]", "_", f"{pmcid}_{os.path.basename(src)}")
            dst_path = os.path.join(staging_dir, safe_key)
            if not os.path.exists(dst_path):
                shutil.copy2(src, dst_path)
            newly_matched[std_key] = (safe_key, dst_path)

    shutil.rmtree(tdir, ignore_errors=True)
    if os.path.exists(tzip):
        os.remove(tzip)

    return newly_matched
