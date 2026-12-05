"""Build the MILK10k lesion table, map hierarchical diagnoses to the 11 MILK10k challenge
categories, make a stratified 70/10/20 split by lesion, and download images.

Outputs
  data/lesions.csv       one row per lesion (clinical + dermoscopic ISIC ids, label, split)
  data/images/<isic_id>.jpg
"""
import csv
import json
import random
import sys
import urllib.request
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

ROOT = Path(__file__).parent
DATA = ROOT / "data"
IMG = DATA / "images"
SEED = 230

# MILK10k challenge taxonomy (11 categories). Codes follow the challenge; mapping below is derived
# from the ISIC Archive hierarchical diagnosis fields (diagnosis_2 / diagnosis_3).
CATEGORIES = {
    "AKIEC": "actinic keratosis / intraepidermal carcinoma (squamous cell carcinoma in situ)",
    "BCC": "basal cell carcinoma",
    "BEN_OTH": "other benign proliferation",
    "BKL": "benign keratinocytic lesion (seborrheic keratosis, solar lentigo, lichen planus-like keratosis)",
    "DF": "dermatofibroma",
    "INF": "inflammatory or infectious condition",
    "MAL_OTH": "other malignant proliferation",
    "MEL": "melanoma",
    "NV": "melanocytic nevus",
    "SCCKA": "invasive squamous cell carcinoma / keratoacanthoma",
    "VASC": "vascular lesion (hemangioma, angiokeratoma, pyogenic granuloma)",
}

# Most specific ISIC diagnosis (diagnosis_3) -> MILK10k code; checked first.
D3_MAP = {
    "Basal cell carcinoma": "BCC",
    "Nevus": "NV",
    "Squamous cell carcinoma, Invasive": "SCCKA",
    "Keratoacanthoma": "SCCKA",
    "Squamous cell carcinoma in situ": "AKIEC",
    "Solar or actinic keratosis": "AKIEC",
    "Melanoma Invasive": "MEL",
    "Melanoma in situ": "MEL",
    "Melanoma metastasis": "MEL",
    "Seborrheic keratosis": "BKL",
    "Lichen planus like keratosis": "BKL",
    "Solar lentigo": "BKL",
    "Clear cell acanthoma": "BKL",
    "Porokeratosis": "BKL",
    "Dermatofibroma": "DF",
    "Hemangioma": "VASC",
    "Angiokeratoma": "VASC",
    "Pyogenic granuloma": "VASC",
    "Molluscum": "INF",
}
# Broader diagnosis_2 group -> MILK10k code, used when diagnosis_3 is missing or unmapped.
D2_MAP = {
    "Benign soft tissue proliferations - Vascular": "VASC",
    "Inflammatory or infectious diseases": "INF",
    "Collision - At least one malignant proliferation": "MAL_OTH",
}


def category(clin):
    """Map an ISIC clinical metadata dict to its MILK10k code via diagnosis_3, then diagnosis_2, or else BEN_OTH."""
    d2, d3 = clin.get("diagnosis_2"), clin.get("diagnosis_3")
    if d3 in D3_MAP:
        return D3_MAP[d3]
    if d2 in D2_MAP:
        return D2_MAP[d2]
    return "BEN_OTH"  # remaining benign groups: adnexal, cysts, collisions (benign), exogenous, etc.


def build_table():
    """Build one row per lesion from data/milk10k_images.jsonl, assign its category and split, and return the rows.

    Writes data/lesions.csv and prints the lesion, split, confirmation-type, and per-category split counts.
    """
    recs = [json.loads(l) for l in open(DATA / "milk10k_images.jsonl")]
    # lesion_id -> {"clin": record, "derm": record}; the ISIC "clinical" metadata block holds the lesion id and
    # diagnoses for both views, while acquisition.image_type tells the two views apart.
    by_lesion = defaultdict(dict)
    for r in recs:
        clin = r["metadata"]["clinical"]
        kind = "derm" if r["metadata"]["acquisition"]["image_type"] == "dermoscopic" else "clin"
        by_lesion[clin["lesion_id"]][kind] = r
    rows = []
    for lid, v in sorted(by_lesion.items()):
        assert set(v) == {"clin", "derm"}, lid  # every lesion has both a close-up and a dermoscopic image
        c = v["clin"]["metadata"]["clinical"]  # labels and demographics are read from the close-up's record
        rows.append({
            "lesion_id": lid,
            "clin_id": v["clin"]["isic_id"],
            "derm_id": v["derm"]["isic_id"],
            "clin_url": v["clin"]["files"]["full"]["url"],
            "derm_url": v["derm"]["files"]["full"]["url"],
            "category": category(c),
            "diagnosis_2": c.get("diagnosis_2") or "",
            "diagnosis_3": c.get("diagnosis_3") or "",
            "diagnosis_4": c.get("diagnosis_4") or "",
            "confirm_type": c.get("diagnosis_confirm_type") or "",
            "site": c.get("anatom_site_1") or "",
            "age": c.get("age_approx") or "",
            "sex": c.get("sex") or "",
        })
    # stratified 70/10/20 split by lesion. Each category's lesions are shuffled with one seeded RNG (categories taken
    # in order of their first lesion id), then the first 10% go to val, the next 20% to test, and the rest to train.
    # The dicts are shared with rows, so this sets each row's split.
    rng = random.Random(SEED)
    by_cat = defaultdict(list)
    for r in rows:
        by_cat[r["category"]].append(r)
    for cat, rs in by_cat.items():
        rng.shuffle(rs)
        n = len(rs)
        n_val, n_test = round(0.1 * n), round(0.2 * n)
        for i, r in enumerate(rs):
            r["split"] = "val" if i < n_val else ("test" if i < n_val + n_test else "train")
    with open(DATA / "lesions.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)
    print("lesions:", len(rows))
    print("split:", Counter(r["split"] for r in rows))
    print("confirm:", Counter(r["confirm_type"] for r in rows))
    tab = Counter((r["category"], r["split"]) for r in rows)
    for cat in CATEGORIES:
        print(f"{cat:8s} train={tab[(cat,'train')]:5d} val={tab[(cat,'val')]:4d} test={tab[(cat,'test')]:4d}")
    return rows


def download(rows, splits):
    """Download the clinical and dermoscopic JPEGs of every lesion in splits to data/images/<isic_id>.jpg.

    Existing files are skipped, downloads run on 16 threads with up to four attempts per image, and the number of
    successful downloads is printed.
    """
    IMG.mkdir(parents=True, exist_ok=True)
    jobs = []
    for r in rows:
        if r["split"] in splits:
            for k in ("clin", "derm"):
                p = IMG / f"{r[k + '_id']}.jpg"
                if not p.exists():
                    jobs.append((r[k + "_url"], p))

    def fetch(job):
        """Download one (url, path) job, returning 1 on success or 0 after four failed attempts (no back-off)."""
        url, p = job
        for _ in range(4):
            try:
                with urllib.request.urlopen(url, timeout=60) as resp:
                    p.write_bytes(resp.read())
                return 1
            except Exception:  # noqa: BLE001
                pass
        return 0

    with ThreadPoolExecutor(16) as ex:
        ok = sum(ex.map(fetch, jobs))
    print(f"downloaded {ok}/{len(jobs)} images")


if __name__ == "__main__":
    rows = build_table()
    splits = set(sys.argv[1:]) or {"train", "val", "test"}  # splits whose images to download, from the command line
    download(rows, splits)
