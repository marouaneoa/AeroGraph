"""Create the offline source snapshot from downloaded NTSB and NASA documents.

See docs/corpus.md for source URLs, selection, and how to reproduce the snapshot.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import re
from html import unescape
from pathlib import Path
from typing import Any

import pdfplumber

from aerograph.ingestion.asrs import ASRS_REPORT_SETS, ASRSIngestor

ROOT = Path(__file__).resolve().parents[1]
SAMPLES = ROOT / "data" / "samples"
NTSB_PAGE = "https://www.ntsb.gov/investigations/Pages/{}.aspx"
CAROL_PDF = "https://data.ntsb.gov/carol-repgen/api/Aviation/ReportMain/GenerateNewestReport/{}/pdf"
PRELIMINARY_PDF = (
    "https://www.ntsb.gov/investigations/Documents/DCA24MA063%20Preliminary%20report.pdf"
)
# These international operations are Part 129 in the official investigation.
EXCLUDED_NTSB = {"DCA13MA120", "DCA17IA148"}


def normalize(text: str) -> str:
    return " ".join(text.replace("\u200b", "").split())


def sha256(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def source_section(
    name: str, text: str, filename: str, status: str, page: int | None = None
) -> dict[str, Any]:
    return {
        "section": name,
        "text": text,
        "text_sha256": sha256(text.encode("utf-8")),
        "file": filename,
        "status": status,
        "page": page,
    }


def html_section(html: str, marker: str, name: str) -> str:
    _, found, body = html.partition(f"</{marker}>")
    if not found:
        return ""
    content = body.split("<!--", 1)[0]
    content = normalize(unescape(re.sub(r"<[^>]+>", " ", content)))
    return content.removeprefix(name).strip()


def pdf_pages(path: Path) -> list[str]:
    with pdfplumber.open(path) as pdf:
        return [page.extract_text() or "" for page in pdf.pages]


def carol_sections(path: Path, source_id: str) -> list[dict[str, Any]]:
    pages = pdf_pages(path)
    if source_id not in pages[0] or not re.search(
        r"Flight Conducted Under:\s+Part (?:121|135)\b", pages[0]
    ):
        raise ValueError(f"Unexpected case or operating part in {path.name}")
    sections = []
    status = "preliminary" if "Preliminary Report" in pages[0] else "final"
    pattern = re.compile(
        r"^(Probable Cause and Findings|Analysis|Factual Information)\s*$", re.MULTILINE
    )
    for number, page in enumerate(pages, start=1):
        for heading in pattern.finditer(page):
            if status == "final" and heading[0] == "Factual Information":
                continue
            end = pattern.search(page, heading.end())
            text = page[heading.end() : end.start() if end else None]
            text = re.split(
                r"\n(?:Page \d|Findings\s*$|Investigation continuing\.|"
                r"This information is preliminary)",
                text,
                maxsplit=1,
                flags=re.MULTILINE,
            )[0]
            text = normalize(text)
            if len(text) > 40:
                sections.append(source_section(heading[0], text, path.name, status, number))
    if status == "preliminary" and not sections:
        text = re.split(r"\nPage 1", pages[0], maxsplit=1)[0]
        text = normalize(text.split("Flight Conducted Under:", 1)[-1].partition("\n")[2])
        if len(text) > 40:
            sections.append(source_section("Preliminary Narrative", text, path.name, status, 1))
    return sections


def ntsb_snapshot(directory: Path, files: dict[str, dict[str, str]]) -> list[dict[str, Any]]:
    output = []
    rows = json.loads((SAMPLES / "ntsb_investigations.json").read_text(encoding="utf-8"))
    for record in rows:
        source_id = record["cm_ntsbNum"]
        parts = {vehicle.get("regulationFlightConductedUnder") for vehicle in record["cm_vehicles"]}
        if source_id in EXCLUDED_NTSB or not parts & {"121", "135"}:
            continue
        page = directory / f"{source_id}.html"
        pdf = directory / f"carol-{record.get('cm_mkey')}.pdf"
        sections = []
        if page.is_file():
            html = page.read_text(encoding="utf-8")
            for marker, name in (
                ("dvWhatHappendTitle", "What Happened"),
                ("dvWhatWeFoundTitle", "What We Found"),
            ):
                text = html_section(html, marker, name)
                if len(text) > 40:
                    sections.append(source_section(name, text, page.name, "final"))
            if sections:
                files[page.name] = {"url": NTSB_PAGE.format(source_id)}
        elif pdf.is_file():
            sections = carol_sections(pdf, source_id)
            if sections:
                files[pdf.name] = {"url": CAROL_PDF.format(record["cm_mkey"])}
        if not sections:
            continue
        if source_id == "DCA24MA063":
            prelim = directory / f"{source_id}-preliminary.pdf"
            if prelim.is_file():
                first_page = pdf_pages(prelim)[0]
                text = normalize(re.split(r"\nPage 1", first_page, maxsplit=1)[0])
                start = text.index("On January 5")
                sections.append(
                    source_section("Preliminary Report", text[start:], prelim.name, "superseded", 1)
                )
                files[prelim.name] = {"url": PRELIMINARY_PDF}
        output.append({"source_id": source_id, "source_type": "ntsb", "sections": sections})
    return output


def asrs_snapshot(directory: Path, files: dict[str, dict[str, str]]) -> list[dict[str, Any]]:
    output = []
    rows = json.loads((SAMPLES / "asrs_incidents.json").read_text(encoding="utf-8"))
    for topic in ("rwy_incur", "mechanic", "upsets"):
        path = directory / f"{topic}.pdf"
        pages = pdf_pages(path)
        pages_seen: dict[str, int] = {}
        in_narratives = False
        for number, page in enumerate(pages, start=1):
            if "Report Narratives" in page:
                in_narratives = True
            if in_narratives:
                for acn in re.findall(r"^ACN:\s*(\d+)", page, re.MULTILINE):
                    pages_seen.setdefault(acn, number)
        ingestor = ASRSIngestor(raw_data_dir=directory)
        parsed = {record["acn"]: record for record in ingestor.parse_pdf_report_set(path)}
        files[path.name] = {"url": ASRS_REPORT_SETS[topic]}
        for row in rows:
            acn = row["acn"]
            if row["topic"] != topic or acn not in pages_seen or acn not in parsed:
                continue
            report = parsed[acn]
            sections = []
            for name, field in (("Synopsis", "synopsis"), ("Narrative", "narrative")):
                text = report[field]
                if not text:
                    continue
                start = pages_seen[acn]
                prefix = " ".join(text.split()[:7])
                page = next(
                    (
                        n
                        for n in range(start, min(start + 8, len(pages) + 1))
                        if prefix in normalize(pages[n - 1])
                    ),
                    None,
                )
                sections.append(source_section(name, text, path.name, "reported", page))
            if sections:
                output.append({"source_id": acn, "source_type": "asrs", "sections": sections})
    return output


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source_directory", type=Path)
    parser.add_argument("--retrieved-on", required=True, help="Snapshot date (YYYY-MM-DD)")
    args = parser.parse_args()
    files: dict[str, dict[str, str]] = {}
    records = ntsb_snapshot(args.source_directory, files)
    records.extend(asrs_snapshot(args.source_directory, files))
    for filename, metadata in files.items():
        metadata["document_version"] = sha256((args.source_directory / filename).read_bytes())
        metadata["retrieved_on"] = args.retrieved_on
    output = {"schema_version": 1, "files": files, "records": records}
    (SAMPLES / "verified_corpus.json").write_text(
        json.dumps(output, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    print(f"Recorded {len(records)} cases from {len(files)} source documents")


if __name__ == "__main__":
    main()
