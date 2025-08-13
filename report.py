
from __future__ import annotations
from reportlab.lib.pagesizes import LETTER
from reportlab.pdfgen import canvas
from reportlab.lib.units import inch
from typing import Dict, Any, Optional
import datetime

def _draw_wrapped_text(c, text, x, y, max_width, leading=14):
    from reportlab.pdfbase.pdfmetrics import stringWidth
    words = text.split()
    line = ""
    for w in words:
        test = (line + " " + w).strip()
        if stringWidth(test, "Helvetica", 10) < max_width:
            line = test
        else:
            c.drawString(x, y, line)
            y -= leading
            line = w
    if line:
        c.drawString(x, y, line)
        y -= leading
    return y

def build_pdf_report(path: str, assumptions: Dict[str, Any], results: Dict[str, Any], notes: Optional[str] = None):
    c = canvas.Canvas(path, pagesize=LETTER)
    width, height = LETTER
    margin = 0.75 * inch
    y = height - margin

    c.setFont("Helvetica-Bold", 16)
    c.drawString(margin, y, "Corporate Valuation & Risk — Summary")
    y -= 20
    c.setFont("Helvetica", 9)
    c.drawString(margin, y, datetime.datetime.now().strftime("%b %d, %Y %H:%M"))
    y -= 24

    c.setFont("Helvetica-Bold", 12)
    c.drawString(margin, y, "Assumption Summary")
    y -= 16
    c.setFont("Helvetica", 10)
    for k, v in assumptions.items():
        y = _draw_wrapped_text(c, f"- {k}: {v}", margin, y, width - 2 * margin)

    y -= 8
    c.setFont("Helvetica-Bold", 12)
    c.drawString(margin, y, "Valuation Results")
    y -= 16
    c.setFont("Helvetica", 10)
    for k, v in results.items():
        y = _draw_wrapped_text(c, f"- {k}: {v}", margin, y, width - 2 * margin)

    if notes:
        y -= 8
        c.setFont("Helvetica-Bold", 12)
        c.drawString(margin, y, "Notes")
        y -= 16
        c.setFont("Helvetica", 10)
        y = _draw_wrapped_text(c, notes, margin, y, width - 2 * margin)

    c.showPage()
    c.save()
