"""Download MILK10k image metadata from the public ISIC Archive API (collection 425).

Writes data/milk10k_images.jsonl with one record per image (10,480 images = 5,240 lesions x 2 views).
Uses only the Python standard library.
"""
import json
import time
import urllib.request
from pathlib import Path

OUT = Path(__file__).parent / "data" / "milk10k_images.jsonl"
URL = "https://api.isic-archive.com/api/v2/images/search/?collections=425&limit=100"  # first page, 100 records


def get(url, tries=5):
    """GET url and return the decoded JSON, retrying with growing back-off and raising RuntimeError if all fail."""
    for i in range(tries):
        try:
            req = urllib.request.Request(url, headers={"User-Agent": "cs230-research-client"})
            with urllib.request.urlopen(req, timeout=60) as r:
                return json.load(r)
        except Exception as e:  # noqa: BLE001
            print("retry", i, e)
            time.sleep(2 * (i + 1))
    raise RuntimeError(url)


def main():
    """Page through the ISIC search results and write each image record as one JSON line to OUT, printing progress."""
    OUT.parent.mkdir(parents=True, exist_ok=True)
    url, n = URL, 0
    with open(OUT, "w") as f:
        while url:
            d = get(url)
            for rec in d["results"]:
                f.write(json.dumps(rec) + "\n")
                n += 1
            url = d.get("next")  # URL of the next page, or None after the last page
            print(n, "/", d.get("count"), flush=True)
    print("wrote", n, "records to", OUT)


if __name__ == "__main__":
    main()
