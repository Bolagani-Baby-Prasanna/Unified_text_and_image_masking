"""Generate realistic sample document images for offline end-to-end testing."""

from __future__ import annotations

from pathlib import Path
from PIL import Image, ImageDraw, ImageFont

OUT_DIR = Path(__file__).resolve().parents[1] / "samples"


def _load_font(size: int, bold: bool = False):
    candidates = (
        ["C:/Windows/Fonts/arialbd.ttf", "C:/Windows/Fonts/calibrib.ttf"]
        if bold
        else ["C:/Windows/Fonts/arial.ttf", "C:/Windows/Fonts/calibri.ttf"]
    )
    for c in candidates:
        if Path(c).exists():
            return ImageFont.truetype(c, size)
    return ImageFont.load_default()


def create_invoice_image(path: Path) -> None:
    w, h = 1200, 1550
    img = Image.new("RGB", (w, h), "white")
    draw = ImageDraw.Draw(img)

    f_title = _load_font(42, bold=True)
    f_h = _load_font(26, bold=True)
    f_body = _load_font(22, bold=False)
    f_small = _load_font(18, bold=False)

    # Header bar
    draw.rectangle([0, 0, w, 120], fill=(30, 58, 138))
    draw.text((60, 35), "VERTEX INDUSTRIAL SOLUTIONS", fill="white", font=f_title)

    # Metadata block
    draw.text((60, 165), "TAX INVOICE", fill=(15, 23, 42), font=f_h)
    meta_left = [
        "Invoice Number: INV-2026-0482",
        "Invoice Date: December 18, 2026",
        "Due Date: January 17, 2027",
        "Vendor: Vertex Industrial Solutions Pvt Ltd",
    ]
    y = 220
    for line in meta_left:
        draw.text((60, y), line, fill=(30, 41, 59), font=f_body)
        y += 38

    meta_right = [
        "Bill To: Meridian Robotics Corp",
        "Customer ID: MRC-9012",
        "Email: accounts@meridianrobotics.example",
        "Location: Bengaluru, India",
    ]
    y = 220
    for line in meta_right:
        draw.text((660, y), line, fill=(30, 41, 59), font=f_body)
        y += 38

    # Line divider
    draw.line([(60, 410), (w - 60, 410)], fill=(148, 163, 184), width=2)

    # Table header
    draw.text((60, 435), "LINE ITEMS SUMMARY", fill=(15, 23, 42), font=f_h)
    draw.rectangle([60, 485, w - 60, 535], fill=(241, 245, 249))
    draw.text((80, 498), "Item Description", fill=(15, 23, 42), font=f_h)
    draw.text((640, 498), "Qty", fill=(15, 23, 42), font=f_h)
    draw.text((790, 498), "Unit Price", fill=(15, 23, 42), font=f_h)
    draw.text((990, 498), "Amount", fill=(15, 23, 42), font=f_h)

    rows = [
        ("Edge Vision Compute Module", "4", "$450.00", "$1,800.00"),
        ("Industrial Servo Actuator Kit", "2", "$620.00", "$1,240.00"),
        ("Calibration and QA Service", "1", "$360.00", "$360.00"),
    ]
    y = 560
    for desc, qty, unit, amt in rows:
        draw.text((80, y), desc, fill=(30, 41, 59), font=f_body)
        draw.text((650, y), qty, fill=(30, 41, 59), font=f_body)
        draw.text((790, y), unit, fill=(30, 41, 59), font=f_body)
        draw.text((990, y), amt, fill=(30, 41, 59), font=f_body)
        draw.line([(60, y + 40), (w - 60, y + 40)], fill=(226, 232, 240), width=1)
        y += 60

    # Totals
    draw.text((760, 780), "Subtotal: $3,400.00", fill=(30, 41, 59), font=f_body)
    draw.text((760, 822), "Tax (10%): $340.00", fill=(30, 41, 59), font=f_body)
    draw.rectangle([740, 868, w - 60, 922], fill=(239, 246, 255), outline=(37, 99, 235), width=2)
    draw.text((760, 882), "Total Amount: $3,740.00", fill=(30, 58, 138), font=f_h)

    # Notes & Terms
    draw.text((60, 990), "PAYMENT TERMS AND NOTES", fill=(15, 23, 42), font=f_h)
    notes = [
        "All hardware components include a 24-month standard manufacturing warranty.",
        "Payment is due within 30 calendar days of the invoice date via wire transfer.",
        "Late balances may incur a 1.5 percent monthly administrative service fee.",
        "- Please reference invoice number INV-2026-0482 on all payment receipts.",
        "- Deliveries were completed and signed on December 16, 2026.",
    ]
    y = 1045
    for n in notes:
        draw.text((60, y), n, fill=(51, 65, 85), font=f_body)
        y += 42

    # Footer
    draw.line([(60, 1455), (w - 60, 1455)], fill=(203, 213, 225), width=1)
    draw.text((60, 1475), "Vertex Industrial Solutions - Confidential Billing Record - Page 1", fill=(100, 116, 139), font=f_small)
    img.save(str(path), format="PNG")


def create_project_brief_image(path: Path) -> None:
    w, h = 1200, 1550
    img = Image.new("RGB", (w, h), "white")
    draw = ImageDraw.Draw(img)

    f_title = _load_font(40, bold=True)
    f_h = _load_font(26, bold=True)
    f_body = _load_font(22, bold=False)
    f_small = _load_font(18, bold=False)

    draw.text((60, 55), "OFFLINE DOCUMENT INTELLIGENCE REPORT", fill=(15, 23, 42), font=f_title)
    draw.line([(60, 115), (w - 60, 115)], fill=(37, 99, 235), width=4)

    draw.text((60, 145), "Prepared By: Dr. Ananya Rao", fill=(51, 65, 85), font=f_body)
    draw.text((650, 145), "Release Date: December 22, 2026", fill=(51, 65, 85), font=f_body)

    draw.text((60, 220), "1. EXECUTIVE OVERVIEW", fill=(30, 58, 138), font=f_h)
    para1 = [
        "This technical report evaluates offline multimodal document processing using",
        "Microsoft LayoutLMv3 inside an air-gapped enterprise environment. Unlike plain",
        "OCR pipelines that flatten text, LayoutLMv3 jointly models words, 2D bounding",
        "boxes, and visual page patches to preserve reading order, headers, and forms.",
    ]
    y = 268
    for line in para1:
        draw.text((60, y), line, fill=(30, 41, 59), font=f_body)
        y += 36

    draw.text((60, 445), "2. KEY EVALUATION RESULTS", fill=(30, 58, 138), font=f_h)
    bullets = [
        "- Structured field extraction accuracy reached 94.2 percent on invoice scans.",
        "- Multi-column reading order errors dropped by 61 percent after layout grouping.",
        "- Average CPU inference latency was 4.8 seconds per page with offline caching.",
        "- Zero external API calls are required during document ingestion or Q&A.",
    ]
    y = 495
    for b in bullets:
        draw.text((60, y), b, fill=(30, 41, 59), font=f_body)
        y += 42

    draw.text((60, 700), "3. ARCHITECTURE FLEXIBILITY", fill=(30, 58, 138), font=f_h)
    para2 = [
        "The platform separates OCR, layout modeling, summarization, and question",
        "answering behind a modular model registry in config/models.json. Engineers",
        "can swap LayoutLMv3-base for LayoutLMv3-large, fine-tuned FUNSD checkpoints,",
        "DistilBART summarizers, or RoBERTa SQuAD2 QA models without rewriting code.",
    ]
    y = 748
    for line in para2:
        draw.text((60, y), line, fill=(30, 41, 59), font=f_body)
        y += 36

    draw.text((60, 935), "4. DEPLOYMENT RECOMMENDATION", fill=(30, 58, 138), font=f_h)
    para3 = [
        "For offline workstations without dedicated GPUs, keep EasyOCR and",
        "LayoutLMv3-base cached locally with SQLite structured export storage.",
        "Enable abstractive summarization models only when additional RAM is available.",
    ]
    y = 982
    for line in para3:
        draw.text((60, y), line, fill=(30, 41, 59), font=f_body)
        y += 36

    draw.line([(60, 1455), (w - 60, 1455)], fill=(203, 213, 225), width=1)
    draw.text((60, 1475), "Internal Technical Brief - LayoutLMv3 Studio - Page 2", fill=(100, 116, 139), font=f_small)
    img.save(str(path), format="PNG")


def main() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    p1 = OUT_DIR / "sample_invoice.png"
    p2 = OUT_DIR / "sample_report.png"
    create_invoice_image(p1)
    create_project_brief_image(p2)
    print(f"Created samples:\n  {p1}\n  {p2}")


if __name__ == "__main__":
    main()
