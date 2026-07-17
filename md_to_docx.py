"""
md_to_docx.py
================
Minimal Markdown -> Word (.docx) converter tailored to the reports in this
project: headings, paragraphs with **bold**, pipe tables, fenced code
blocks, and image references (relative to the markdown file).

Usage: python md_to_docx.py <input.md> <output.docx>
"""

import re
import sys
import os

from docx import Document
from docx.shared import Inches, Pt, RGBColor
from docx.enum.text import WD_ALIGN_PARAGRAPH
from docx.oxml.ns import qn
from docx.oxml import OxmlElement

URL_RE = re.compile(r"(https?://[^\s()]+[^\s.,()])")


def add_hyperlink(paragraph, url, text):
    """Insert a real clickable hyperlink run (equivalent to Word's Ctrl+K)."""
    part = paragraph.part
    r_id = part.relate_to(
        url, "http://schemas.openxmlformats.org/officeDocument/2006/relationships/hyperlink",
        is_external=True,
    )
    hyperlink = OxmlElement("w:hyperlink")
    hyperlink.set(qn("r:id"), r_id)

    run = OxmlElement("w:r")
    rPr = OxmlElement("w:rPr")
    color = OxmlElement("w:color")
    color.set(qn("w:val"), "0563C1")
    rPr.append(color)
    underline = OxmlElement("w:u")
    underline.set(qn("w:val"), "single")
    rPr.append(underline)
    run.append(rPr)
    t = OxmlElement("w:t")
    t.text = text
    run.append(t)
    hyperlink.append(run)
    paragraph._p.append(hyperlink)


def add_bold_runs(paragraph, text):
    parts = re.split(r"(\*\*.*?\*\*)", text)
    for part in parts:
        if part.startswith("**") and part.endswith("**"):
            paragraph.add_run(part[2:-2]).bold = True
        elif part:
            code_parts = re.split(r"(`.*?`)", part)
            for cp in code_parts:
                if cp.startswith("`") and cp.endswith("`"):
                    run = paragraph.add_run(cp[1:-1])
                    run.font.name = "Consolas"
                else:
                    add_links(paragraph, cp)


def add_links(paragraph, text):
    pos = 0
    for m in URL_RE.finditer(text):
        if m.start() > pos:
            paragraph.add_run(text[pos:m.start()])
        add_hyperlink(paragraph, m.group(1), m.group(1))
        pos = m.end()
    if pos < len(text):
        paragraph.add_run(text[pos:])


def add_table(doc, rows):
    header, _, *body = rows
    cols = [c.strip() for c in header.strip("|").split("|")]
    table = doc.add_table(rows=1, cols=len(cols))
    table.style = "Table Grid"
    for i, c in enumerate(cols):
        table.rows[0].cells[i].paragraphs[0].add_run(c).bold = True
    for r in body:
        cells = [c.strip() for c in r.strip("|").split("|")]
        row = table.add_row()
        for i, c in enumerate(cells):
            row.cells[i].text = c
    doc.add_paragraph()


def convert(md_path, docx_path):
    base_dir = os.path.dirname(os.path.abspath(md_path))
    with open(md_path, encoding="utf-8") as f:
        lines = f.readlines()

    doc = Document()
    for section in doc.sections:
        section.left_margin = Inches(1)
        section.right_margin = Inches(1)
    style = doc.styles["Normal"]
    style.font.name = "Calibri"
    style.font.size = Pt(11)

    i = 0
    n = len(lines)
    while i < n:
        line = lines[i].rstrip("\n")
        stripped = line.strip()

        if not stripped:
            i += 1
            continue

        # fenced code block
        if stripped.startswith("```"):
            i += 1
            code_lines = []
            while i < n and not lines[i].strip().startswith("```"):
                code_lines.append(lines[i].rstrip("\n"))
                i += 1
            i += 1
            p = doc.add_paragraph()
            run = p.add_run("\n".join(code_lines))
            run.font.name = "Consolas"
            run.font.size = Pt(9)
            p.paragraph_format.left_indent = Inches(0.3)
            continue

        # heading
        m = re.match(r"^(#{1,4})\s+(.*)$", stripped)
        if m:
            level = len(m.group(1))
            doc.add_heading(m.group(2).strip(), level=level)
            i += 1
            continue

        # image ![alt](path)
        m = re.match(r"^!\[[^\]]*\]\(([^)]+)\)$", stripped)
        if m:
            img_path = os.path.normpath(os.path.join(base_dir, m.group(1)))
            if os.path.exists(img_path):
                doc.add_picture(img_path, width=Inches(6))
                last_p = doc.paragraphs[-1]
                last_p.alignment = WD_ALIGN_PARAGRAPH.CENTER
            i += 1
            continue

        # table
        if stripped.startswith("|"):
            table_lines = []
            while i < n and lines[i].strip().startswith("|"):
                table_lines.append(lines[i].strip())
                i += 1
            add_table(doc, table_lines)
            continue

        # bullet / numbered list
        m = re.match(r"^(\d+)\.\s+(.*)$", stripped)
        if m:
            p = doc.add_paragraph(style="List Number")
            add_bold_runs(p, m.group(2))
            i += 1
            continue
        if stripped.startswith("- "):
            p = doc.add_paragraph(style="List Bullet")
            add_bold_runs(p, stripped[2:])
            i += 1
            continue

        # horizontal rule
        if stripped in ("---", "***"):
            doc.add_paragraph()
            i += 1
            continue

        # normal paragraph (collect wrapped lines until blank)
        para_lines = [stripped]
        i += 1
        while i < n and lines[i].strip() and not lines[i].strip().startswith(("#", "-", "|", "```", "![", "---")):
            para_lines.append(lines[i].strip())
            i += 1
        p = doc.add_paragraph()
        add_bold_runs(p, " ".join(para_lines))

    doc.save(docx_path)
    print(f"Saved: {docx_path}")


if __name__ == "__main__":
    if len(sys.argv) != 3:
        print("Usage: python md_to_docx.py <input.md> <output.docx>")
        sys.exit(1)
    convert(sys.argv[1], sys.argv[2])
