#!/usr/bin/env python3
"""Build a clean PDF from the preprint Markdown draft (no LaTeX on this box).
Simple parser: headings, paragraphs, bullet lists, tables, bold/italic inline.
Usage: python3 build-preprint-pdf.py <draft.md> <out.pdf>
"""
import re, sys
from fpdf import FPDF

SERIF = "/usr/share/fonts/truetype/dejavu/DejaVuSerif.ttf"
SERIF_B = "/usr/share/fonts/truetype/dejavu/DejaVuSerif-Bold.ttf"
SERIF_I = "/usr/share/fonts/truetype/dejavu/DejaVuSerif.ttf"  # no serif italic on this box; italic renders upright
SANS = "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf"
SANS_B = "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf"

class PDF(FPDF):
    def footer(self):
        if self.page_no() == 1:
            return
        self.set_y(-15)
        self.set_font("Serif", "", 8)
        self.set_text_color(120, 120, 120)
        self.cell(0, 10, f"Draft — not submitted  |  page {self.page_no()}", align="C")

def parse_inline(text):
    """Split text into (style, chunk) runs: style in '', 'b', 'i'."""
    parts = re.split(r"(\*\*[^*]+\*\*|\*[^*]+\*)", text)
    runs = []
    for p in parts:
        if not p:
            continue
        if p.startswith("**") and p.endswith("**"):
            runs.append(("b", p[2:-2]))
        elif p.startswith("*") and p.endswith("*") and len(p) > 2:
            runs.append(("i", p[1:-1]))
        else:
            runs.append(("", p))
    return runs

def write_runs(pdf, runs, size=11):
    for style, chunk in runs:
        pdf.set_font("Serif", style, size)
        pdf.write(size * 0.55, chunk)
    pdf.ln(size * 0.85)

def main(src, out):
    lines = open(src).read().splitlines()
    pdf = PDF(format="A4")
    pdf.set_auto_page_break(auto=True, margin=22)
    pdf.add_font("Serif", "", SERIF, uni=True)
    pdf.add_font("Serif", "B", SERIF_B, uni=True)
    pdf.add_font("Serif", "I", SERIF_I, uni=True)
    pdf.add_font("Sans", "", SANS, uni=True)
    pdf.add_font("Sans", "B", SANS_B, uni=True)
    pdf.set_margins(22, 20, 22)
    pdf.add_page()

    in_table = False
    table_rows = []

    def flush_table():
        nonlocal in_table, table_rows
        if not table_rows:
            in_table = False
            return
        # drop separator row (|---|---|)
        rows = [r for r in table_rows if not all(set(c.strip()) <= set("-: ") for c in r)]
        if not rows:
            table_rows, in_table = [], False
            return
        ncols = max(len(r) for r in rows)
        w = (pdf.w - pdf.l_margin - pdf.r_margin) / ncols
        # column widths: first col wider for tables with a label col
        widths = [w] * ncols
        pdf.set_font("Sans", "", 8.5)
        for i, row in enumerate(rows):
            h = 6
            for j, cell in enumerate(row):
                # estimate height
                lines_n = max(1, len(pdf.multi_cell(w - 2, 5, cell, split_only=True)) if cell.strip() else 1)
                h = max(h, lines_n * 5 + 2)
            if pdf.get_y() + h > pdf.h - 22:
                pdf.add_page()
            x0 = pdf.get_x()
            y0 = pdf.get_y()
            for j, cell in enumerate(row):
                pdf.set_xy(x0 + j * w, y0)
                pdf.set_font("Sans", "B" if i == 0 else "", 8.5)
                if i == 0:
                    pdf.set_fill_color(235, 235, 235)
                else:
                    pdf.set_fill_color(255, 255, 255)
                pdf.cell(w, h, "", border=1, fill=True)
                pdf.set_xy(x0 + j * w + 1, y0 + 1)
                pdf.multi_cell(w - 2, 5, cell.strip(), border=0)
            pdf.set_y(y0 + h)
        pdf.ln(3)
        table_rows, in_table = [], False

    for line in lines:
        s = line.strip()
        if s.startswith("|"):
            cells = [c.strip() for c in s.strip("|").split("|")]
            table_rows.append(cells)
            in_table = True
            continue
        if in_table:
            flush_table()
        if not s:
            pdf.ln(3)
            continue
        if s.startswith("# "):
            pdf.ln(4)
            pdf.set_font("Sans", "B", 17)
            pdf.multi_cell(0, 8, s[2:].strip())
            pdf.ln(2)
        elif s.startswith("## "):
            pdf.ln(6)
            pdf.set_font("Sans", "B", 13.5)
            pdf.multi_cell(0, 7, s[3:].strip())
            pdf.ln(1)
        elif s.startswith("### "):
            pdf.ln(4)
            pdf.set_font("Sans", "B", 11.5)
            pdf.multi_cell(0, 6, s[4:].strip())
        elif s.startswith("> "):
            pdf.set_text_color(80, 80, 80)
            pdf.set_font("Serif", "I", 10.5)
            pdf.set_x(pdf.l_margin + 6)
            pdf.multi_cell(pdf.w - pdf.l_margin - pdf.r_margin - 6, 5.5, s[2:].strip())
            pdf.set_text_color(0, 0, 0)
            pdf.ln(2)
        elif s.startswith("- ") or re.match(r"^\d+\. ", s):
            bullet = "•  " if s.startswith("- ") else ""
            text = s[2:] if s.startswith("- ") else re.sub(r"^\d+\. ", "", s)
            pdf.set_font("Serif", "", 11)
            x0 = pdf.get_x()
            pdf.set_x(pdf.l_margin + 6)
            pdf.write(6, bullet)
            # inline runs for the rest
            for style, chunk in parse_inline(text):
                pdf.set_font("Serif", style, 11)
                pdf.write(6, chunk)
            pdf.ln(7)
        elif s.startswith("**") and s.endswith("**") and len(s) < 200:
            pdf.set_font("Serif", "B", 10.5)
            pdf.multi_cell(0, 5.5, s.strip("*"))
            pdf.ln(2)
        else:
            pdf.set_font("Serif", "", 11)
            # justify-ish: write runs inline
            for style, chunk in parse_inline(s):
                pdf.set_font("Serif", style, 11)
                pdf.write(6, chunk)
            pdf.ln(7)
    if in_table:
        flush_table()
    pdf.output(out)
    print("wrote", out, "pages:", pdf.pages_count)

if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2])
