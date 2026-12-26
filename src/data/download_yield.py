"""Download the CRS yield PDFs whose URLs were confirmed; list the others to fetch by hand.

Run:  python -m src.data.download_yield
"""
from __future__ import annotations

from pathlib import Path

import requests

from src.data.yield_extract import load_config

CRS_INDEX = "https://agripunjab.gov.pk/crs-services"


def main() -> int:
    cfg = load_config()
    out = Path(cfg["paths"]["yield_pdf_dir"])
    out.mkdir(parents=True, exist_ok=True)
    planned = {r["file"] for r in cfg["yield_reports"]}
    manual = []
    for rep in cfg["yield_reports"] + cfg.get("optional_yield_reports", []):
        dest = out / rep["file"]
        tag = "planned " if rep["file"] in planned else "optional"
        if dest.exists():
            print(f"have     [{tag}] {rep['file']}")
        elif rep["url"]:
            try:
                r = requests.get(rep["url"], timeout=60, headers={"User-Agent": "Mozilla/5.0"})
                ok = r.status_code == 200 and r.content[:4] == b"%PDF"
            except requests.RequestException as exc:
                r, ok = None, False
                print(f"error    {rep['file']}: {exc}")
            if ok:
                dest.write_bytes(r.content)
                print(f"saved    [{tag}] {rep['file']} ({len(r.content) // 1024} KB)")
            else:
                manual.append((tag, rep))
        else:
            manual.append((tag, rep))
    for tag, rep in manual:
        print(f"MANUAL   [{tag}] {rep['file']}  report {rep['report_season']}: {rep['url_status']}")
    print(f"Index of CRS reports: {CRS_INDEX}")
    return 1 if any(t == "planned " for t, _ in manual) else 0


if __name__ == "__main__":
    raise SystemExit(main())
