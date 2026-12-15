"""Verify PDF text and independently render every page with PDFium."""
from __future__ import annotations
import json
import re
from pathlib import Path
import pypdfium2 as pdfium
from pypdf import PdfReader
from pf_presentation_content import presentation_content

ROOT = Path(__file__).resolve().parents[1]
TMP = ROOT / "tmp/pdfs"


def main() -> None:
    reports = []
    metrics = json.loads((ROOT / "outputs/pf_sus/metrics.json").read_text(encoding="utf-8"))
    slides = presentation_content(metrics)
    for filename, prefix, expected in (("PF_SUS_Presentation_EN.pdf", "slide", len(slides)),
                                       ("PF_SUS_Presentation_Notes_TR.pdf", "notes", None),
                                       ("PF_SUS_Turkce_Konusma_Metni.pdf", "script", None)):
        path = ROOT / "output/pdf" / filename
        reader = PdfReader(path)
        if expected is not None and len(reader.pages) != expected:
            raise ValueError(f"Unexpected page count: {filename}: {len(reader.pages)}")
        full_text = "\n".join(p.extract_text() or "" for p in reader.pages)
        if re.search(r"\b(?:EEE|CENG)\b", full_text):
            raise ValueError("Department abbreviation remains in the delivered PDF.")
        if "\ufffd" in full_text or "\u25a0" in full_text:
            raise ValueError("Possible missing glyph in PDF text.")
        if prefix == "slide" and re.search(r"[ğĞıİşŞçÇöÖüÜ]", full_text):
            raise ValueError("Turkish content found in the English slide PDF.")
        tokens = (["6.00%", "7.80%", "63.25%", "65.38%", "61.68%"] if prefix == "slide" else
                  ["Türkçe", "English", "T_avg"] if prefix == "notes" else
                  ["Sunucu 1", "Sunucu 2", "Nakagami", "MLP", "Slayt 28"])
        if not all(token in full_text for token in tokens):
            raise ValueError("Expected report values or guide labels missing.")
        if prefix == "slide":
            for index, slide in enumerate(slides):
                text = reader.pages[index].extract_text() or ""
                if slide["title"].splitlines()[0] not in text:
                    raise ValueError(f"Wrong slide title at page {index + 1}")
                if "ENG401" not in text:
                    raise ValueError(f"Course footer missing on page {index + 1}")
            if re.search(r"Presenter\s+[12]", full_text) or "Results across channel conditions" in full_text:
                raise ValueError("Removed presenter labels or removed comparison chart remain")
            required = ["Why Nakagami-m?", "Why an MLP?", "Alternative learning models",
                        "Closed-loop", "21,834", "210", "Energy"]
            if not all(token.lower() in full_text.lower() for token in required):
                raise ValueError("A required design rationale or limitation is missing")
        if prefix == "script":
            for index in range(1, sum(not s.get("backup") for s in slides) + 1):
                if f"Slayt {index} - " not in full_text:
                    raise ValueError(f"Speaking script missing for slide {index}")
        doc = pdfium.PdfDocument(str(path))
        for index in range(len(doc)):
            page = doc[index]
            bitmap = page.render(scale=1.4 if prefix == "slide" else 1.3)
            bitmap.to_pil().save(TMP / f"{prefix}-{index+1:02d}.png")
            bitmap.close()
            page.close()
        doc.close()
        reports.append(dict(file=filename, pages=len(reader.pages), bytes=path.stat().st_size, rendered=True))
        print(f"{filename}: {len(reader.pages)} pages rendered and text checked")
    (TMP / "verification.json").write_text(json.dumps(reports, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
