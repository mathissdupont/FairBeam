"""Private visual-QA contact sheets. Final artifacts are the two PDFs."""
from pathlib import Path
from PIL import Image, ImageDraw
from pypdf import PdfReader

ROOT = Path(__file__).resolve().parents[1]
TMP = ROOT / "tmp/pdfs"

for prefix, name, columns, count, scale in (
    ("slide", "PF_SUS_Presentation_EN.pdf", 2, 4, .6),
    ("notes", "PF_SUS_Presentation_Notes_TR.pdf", 3, 3, .72),
    ("script", "PF_SUS_Turkce_Konusma_Metni.pdf", 3, 3, .72),
):
    total = len(PdfReader(ROOT / "output/pdf" / name).pages)
    for start in range(1, total + 1, count):
        images = []
        for n in range(start, min(total + 1, start + count)):
            with Image.open(TMP / f"{prefix}-{n:02d}.png") as im:
                images.append(im.resize((round(im.width * scale), round(im.height * scale))))
        w, h = images[0].size
        sheet = Image.new("RGB", (w * columns, h * ((len(images) + columns - 1) // columns)), "white")
        for i, im in enumerate(images):
            sheet.paste(im, ((i % columns) * w, (i // columns) * h))
        sheet.save(TMP / f"contact-{prefix}-{start:02d}.jpg", quality=91)
    print(prefix, total, "pages arranged for visual inspection")
