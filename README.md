# Multimodal Medical RAG & Dataset Curation Pipeline

An end-to-end data engineering and Vision-Language Model (VLM) curation pipeline built to index, reconcile, filter, and publish clinical imagery for a multimodal medical Retrieval-Augmented Generation (RAG) system (`SMM_Project`).

## Overview

Building a reliable multimodal medical RAG pipeline requires matching real-world clinical images to the exact patient case without leaking diagnostic answers or polluting the vector store with statistical charts. 

This pipeline processes **1,785 unique clinical cases** across **13 infectious and dermatological diseases** (e.g., *Leishmaniasis, Dengue, Miliary TB, Melioidosis, Scrub Typhus*), reconciles legacy image archives with **Europe PMC** supplementary APIs, filters non-clinical figures using **Gemini / Ollama VLMs**, and pushes the curated dataset to **Hugging Face Hub**.

## Pipeline Workflow

1. **Canonical Case & `PMCID` Indexing (`src/build_case_index.py`)**
   - Parses 13 cleaned disease JSON datasets (`clinical_rag_dataset_repaired_v2.zip`) to build a unified index of **1,785 `case_id`s** and **4,283 unique expected images**.
   - Flags multi-case articles (`_01`, `_02` splits like `PMC9092716`) and co-infection cases on the same patient to prevent cross-case image misassignment.

2. **Archive Reconciliation & Europe PMC Recovery (`src/reconcile_and_fetch.py`)**
   - Scans existing local storage (12,134+ files) using normalized `<PMCID>_<filename>` keys, matching **4,245/4,283** declared figures.
   - Automatically queries the **Europe PMC RESTful API** (`supplementaryFiles`) to download and extract missing `.zip` archives, recovering **31 additional clinical figures** (reaching **99.8% coverage** of available PMC assets).

3. **VLM Quality Filtering & Data Leakage Prevention (`src/vlm_curator.py`)**
   - Runs corruption checks (`PIL.Image.verify()`) and downscales images (`max 1024px` Lanczos thumbnail) to prevent memory/payload bottlenecks.
   - Uses **Gemini (`2.5-flash` / `2.0-flash`)** or **Ollama (`llama3.2-vision`)** with automatic quota-exhaustion fallback (`pending_vlm_review.json`) and atomic JSON checkpointing.
   - Extracts a strict 5-field JSON schema (`category`, `modality`, `anatomical_site`, `visual_findings`, `pertinent_features`) with anti-label-leakage rules (forbidding the VLM from naming diseases or organisms).
   - **Data Partitioning for Zero-Leakage Retrieval:**
     - `clean_images_final` (**2,682 images**, `use_in_query: true`): Patient clinical photos & medical imaging (X-ray/CT/MRI) safe for $T_0$ diagnostic queries.
     - `microscopy_reference` (**819 images**, `use_in_query: false`): Lab smears/stains separated to prevent late-stage pathogen leakage at initial query time.

4. **Dataset Synchronization & Hugging Face Publishing (`notebooks/`)**
   - Syncs verified metadata back into all 13 disease JSON files and uploads the curated dataset (`3,525 clean images` + audit reports) to Hugging Face Hub.

## Repository Structure

```text
Multimodal-Medical-RAG-Pipeline/
├── notebooks/
│   └── SMM_Project_Image_Curation.ipynb   # Full end-to-end Google Colab pipeline
├── src/
│   ├── build_case_index.py                # Step 1: Canonical case_id & PMCID indexer
│   ├── reconcile_and_fetch.py             # Step 2: Local archive matcher & Europe PMC downloader
│   └── vlm_curator.py                     # Step 3: Fault-tolerant VLM filter & JSON updater
└── README.md
