"""End-to-end check of the real PDF path (pdfplumber text extraction, config, overrides, outputs).

PDFs are generated here from the same real report rows used in the other tests, so this checks the
software path, not the real files. Skipped if reportlab is not installed.
"""
import shutil
from pathlib import Path

import pandas as pd
import pytest
import yaml

reportlab = pytest.importorskip("reportlab")
from reportlab.lib.pagesizes import A4  # noqa: E402
from reportlab.pdfgen import canvas  # noqa: E402

from src.data.yield_extract import extract_from_texts, extract_report, main  # noqa: E402
from tests.test_yield_real_rows import pages_2122, pages_2324  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]


def write_pdf(path: Path, pages: list[str]) -> None:
    c = canvas.Canvas(str(path), pagesize=A4)
    for text in pages:
        y = 800
        c.setFont("Helvetica", 8)
        for line in text.splitlines():
            c.drawString(40, y, line)
            y -= 11
        c.showPage()
    c.save()


def test_pdf_text_round_trip_matches_the_text_parser(tmp_path):
    for name, pages in (("Final Rabi Estimates 2021-22.pdf", pages_2122()),
                        ("Final Rabi Estimates 2023-24.pdf", pages_2324())):
        write_pdf(tmp_path / name, pages)
        from_pdf = extract_report(tmp_path / name)
        from_text = extract_from_texts(pages, name)
        cols = ["table", "role", "season", "district_raw", "district_id", "value", "row_check"]
        pd.testing.assert_frame_equal(from_pdf[cols].reset_index(drop=True), from_text[cols].reset_index(drop=True))


def test_command_line_run_writes_all_outputs_and_applies_the_documented_overrides(tmp_path, monkeypatch):
    pdf_dir = tmp_path / "pdfs"
    pdf_dir.mkdir()
    write_pdf(pdf_dir / "Final Rabi Estimates 2021-22.pdf", pages_2122())
    write_pdf(pdf_dir / "Final Rabi Estimates 2023-24.pdf", pages_2324())
    shutil.copy(ROOT / "data/raw/yield_overrides.csv", tmp_path / "overrides.csv")
    cfg = yaml.safe_load((ROOT / "configs/config.yaml").read_text())
    cfg["seasons_harvest_year"] = [2021, 2022, 2023, 2024]
    cfg["paths"].update({k: str(tmp_path / "out" / Path(v).name) for k, v in cfg["paths"].items()})
    cfg["paths"]["yield_pdf_dir"] = str(pdf_dir)
    cfg["paths"]["yield_overrides_csv"] = str(tmp_path / "overrides.csv")
    cfg["expected_plan"] = {k: v for k, v in cfg["expected_plan"].items() if k in (2021, 2022, 2023, 2024)}
    (tmp_path / "cfg.yaml").write_text(yaml.safe_dump(cfg))
    code = main(["--config", str(tmp_path / "cfg.yaml")])
    assert code == 1                                  # the excerpts contain only some districts, so errors are expected
    out = tmp_path / "out"
    val = pd.read_csv(out / "yield_validation.csv")
    errs = val[val.level == "error"]
    assert errs.detail.str.contains("missing districts").all(), errs      # nothing else is wrong
    y = pd.read_csv(out / "yield.csv")
    assert sorted(y.season.unique()) == [2021, 2022, 2023, 2024]
    audit = pd.read_csv(out / "yield_overrides_applied.csv")
    assert sorted(audit.district_raw) == ["Attock", "R.Y. Khan", "Sargodha"]
    assert sorted(audit.printed_value) == pytest.approx([23.15, 59.89, 296.93])
    for name in ("yield_coverage.csv", "yield_crosscheck.csv"):
        assert (out / name).exists()
