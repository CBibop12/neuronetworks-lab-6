"""
Збирає Word-версію звіту: report.md -> report.docx.

Розбирає ту підмножину Markdown, що використана у звіті (заголовки, абзаци,
списки, таблиці, рисунки з підписами, **жирний**, *курсив*, `код`,
<sub>/<sup>, посилання), а формули $$…$$ вставляє як рівняння Word (OMML).

Запуск: .venv/bin/python build_docx.py
"""
import os
import re

from docx import Document
from docx.enum.table import WD_TABLE_ALIGNMENT
from docx.enum.text import WD_ALIGN_PARAGRAPH
from docx.oxml import parse_xml
from docx.oxml.ns import nsdecls, qn
from docx.shared import Cm, Pt, RGBColor
from PIL import Image

HERE = os.path.dirname(os.path.abspath(__file__))
SRC = os.path.join(HERE, "report.md")
OUT = os.path.join(HERE, "report.docx")

FONT = "Times New Roman"
BODY_PT = 14
TEXT_WIDTH_CM = 21.0 - 2.5 - 1.5  # A4 мінус ліве та праве поля

# --------------------------------------------------------------------------- OMML
M_NS = 'xmlns:m="http://schemas.openxmlformats.org/officeDocument/2006/math"'


def r(text, plain=False):
    """Текстовий елемент формули (курсив, якщо plain=False)."""
    sty = '<m:rPr><m:sty m:val="p"/></m:rPr>' if plain else ""
    text = text.replace("&", "&amp;").replace("<", "&lt;").replace(">", "&gt;")
    return ('%s<w:rPr><w:rFonts w:ascii="Cambria Math" w:hAnsi="Cambria Math"/></w:rPr>'
            '<m:t xml:space="preserve">%s</m:t>' % (sty, text)).join(["<m:r>", "</m:r>"])


def p_(text):
    return r(text, plain=True)


def sub(base, s):
    return "<m:sSub><m:e>%s</m:e><m:sub>%s</m:sub></m:sSub>" % (base, s)


def sup(base, s):
    return "<m:sSup><m:e>%s</m:e><m:sup>%s</m:sup></m:sSup>" % (base, s)


def subsup(base, s, t):
    return ("<m:sSubSup><m:e>%s</m:e><m:sub>%s</m:sub><m:sup>%s</m:sup></m:sSubSup>"
            % (base, s, t))


def nary(lo, hi, body):
    hide = "" if hi else '<m:supHide m:val="1"/>'
    return ('<m:nary><m:naryPr><m:chr m:val="∑"/><m:limLoc m:val="undOvr"/>%s</m:naryPr>'
            '<m:sub>%s</m:sub><m:sup>%s</m:sup><m:e>%s</m:e></m:nary>' % (hide, lo, hi, body))


def cases(rows):
    eq = "".join("<m:e>%s</m:e>" % row for row in rows)
    return ('<m:d><m:dPr><m:begChr m:val="{"/><m:endChr m:val=""/></m:dPr>'
            '<m:e><m:eqArr>%s</m:eqArr></m:e></m:d>' % eq)


def omath_para(content):
    return ('<m:oMathPara %s %s><m:oMath>%s</m:oMath></m:oMathPara>'
            % (M_NS, nsdecls("w"), content))


U_out_i = sub(r("U"), p_("вих.") + r("i"))
U_out_j = sub(r("U"), p_("вих.") + r("j"))
net_in = (nary(r("j"), "", sub(r("w"), r("ji")) + U_out_j + p_("(") + r("t") + p_("−1)"))
          + p_("−") + sub(p_("θ"), r("i")))
GAP = p_("    ")

F_SIGN = (U_out_i + p_("(") + r("t") + p_(")=") + cases([
    p_("1,") + GAP + net_in + p_(">0,"),
    p_("−1,") + GAP + net_in + p_("<0,"),
    U_out_i + p_("(") + r("t") + p_("−1),") + GAP + net_in + p_("=0."),
]))

F_HEBB = (sub(r("w"), r("ij")) + p_("=")
          + nary(r("k") + p_("=1"), p_("3"), subsup(r("s"), r("i"), r("k")) + subsup(r("s"), r("j"), r("k")))
          + p_(",    ") + sub(r("w"), r("ij")) + p_("=") + sub(r("w"), r("ji"))
          + p_(",    ") + sub(r("w"), r("ii")) + p_("=0."))

F_CROSS = (sub(r("h"), r("i")) + p_("=")
           + nary(r("j"), "", sub(r("w"), r("ij")) + subsup(r("s"), r("j"), p_("1")))
           + p_("=(") + r("n") + p_("−1)") + subsup(r("s"), r("i"), p_("1")) + p_("+")
           + nary(r("k") + p_("≠1"), "",
                  subsup(r("s"), r("i"), r("k")) + p_("(") + sup(r("S"), r("k")) + p_("·")
                  + sup(r("S"), p_("1")) + p_("−") + subsup(r("s"), r("i"), r("k"))
                  + subsup(r("s"), r("i"), p_("1")) + p_(")")))

FORMULAS = [F_SIGN, F_HEBB, F_CROSS]

# ------------------------------------------------------------------- inline text
TOKEN = re.compile(r"(\*\*|\*|`[^`]*`|</?sub>|</?sup>|\[[^\]]*\]\([^)]*\))")


def add_inline(par, text, size=None, base_bold=False, base_italic=False):
    """Додає до абзацу текст з розміткою **…**, *…*, `…`, <sub>, <sup>, [..](..)."""
    bold, italic, subs, sups = base_bold, base_italic, False, False
    for part in TOKEN.split(text):
        if not part:
            continue
        if part == "**":
            bold = not bold
            continue
        if part == "*":
            italic = not italic
            continue
        if part in ("<sub>", "</sub>"):
            subs = part == "<sub>"
            continue
        if part in ("<sup>", "</sup>"):
            sups = part == "<sup>"
            continue
        code = False
        if part.startswith("`") and part.endswith("`") and len(part) > 1:
            part, code = part[1:-1], True
        m = re.match(r"\[([^\]]*)\]\([^)]*\)$", part)
        if m:
            part, code = m.group(1), True
        run = par.add_run(part.replace("&emsp;", " "))
        run.bold = bold
        run.italic = italic
        if subs:
            run.font.subscript = True
        if sups:
            run.font.superscript = True
        if code:
            run.font.name = "Consolas"
            run.font.size = Pt((size or BODY_PT) - 2)
        elif size:
            run.font.size = Pt(size)


# ---------------------------------------------------------------------- styles
def set_font(style, size=None, bold=None, color=None):
    style.font.name = FONT
    rpr = style.element.get_or_add_rPr()
    rfonts = rpr.find(qn("w:rFonts"))
    if rfonts is None:
        rfonts = parse_xml("<w:rFonts %s/>" % nsdecls("w"))
        rpr.append(rfonts)
    for attr in ("w:ascii", "w:hAnsi", "w:cs", "w:eastAsia"):
        rfonts.set(qn(attr), FONT)
    for attr in ("w:asciiTheme", "w:hAnsiTheme", "w:cstheme", "w:eastAsiaTheme"):
        if rfonts.get(qn(attr)) is not None:
            del rfonts.attrib[qn(attr)]
    if size:
        style.font.size = Pt(size)
    if bold is not None:
        style.font.bold = bold
    if color is not None:
        style.font.color.rgb = color


def setup(doc):
    sec = doc.sections[0]
    sec.page_width, sec.page_height = Cm(21.0), Cm(29.7)
    sec.left_margin, sec.right_margin = Cm(2.5), Cm(1.5)
    sec.top_margin, sec.bottom_margin = Cm(2.0), Cm(2.0)

    normal = doc.styles["Normal"]
    set_font(normal, BODY_PT)
    pf = normal.paragraph_format
    pf.space_before, pf.space_after = Pt(0), Pt(6)
    pf.line_spacing = 1.15

    black = RGBColor(0, 0, 0)
    for name, size in [("Title", 20), ("Heading 1", 17), ("Heading 2", 15), ("Heading 3", 14)]:
        st = doc.styles[name]
        set_font(st, size, bold=True, color=black)
        st.font.italic = False
        st.paragraph_format.keep_with_next = True
        st.paragraph_format.space_before = Pt(14 if name != "Title" else 0)
        st.paragraph_format.space_after = Pt(6)
    doc.styles["Title"].paragraph_format.alignment = WD_ALIGN_PARAGRAPH.CENTER
    # прибираємо лінію під стилем Title
    ppr = doc.styles["Title"].element.get_or_add_pPr()
    for b in ppr.findall(qn("w:pBdr")):
        ppr.remove(b)
    for name in ("List Bullet", "List Bullet 2"):
        set_font(doc.styles[name], BODY_PT)


def shade(cell, fill):
    cell._tc.get_or_add_tcPr().append(
        parse_xml('<w:shd %s w:val="clear" w:color="auto" w:fill="%s"/>' % (nsdecls("w"), fill)))


def split_row(line):
    return [c.strip() for c in line.strip().strip("|").split("|")]


# ------------------------------------------------------------------------ build
def build():
    md = open(SRC, encoding="utf-8").read()
    formulas = iter(FORMULAS)
    md = re.sub(r"\$\$(.+?)\$\$", lambda m: "@@FORMULA@@", md, flags=re.S)
    lines = md.split("\n")

    doc = Document()
    setup(doc)

    i = 0
    while i < len(lines):
        line = lines[i]
        s = line.strip()

        if not s:
            i += 1
            continue

        # ---- заголовки
        m = re.match(r"^(#{1,4}) (.*)$", s)
        if m:
            level = len(m.group(1))
            if level == 1:
                h = doc.add_paragraph(style="Title")
                add_inline(h, m.group(2), base_bold=True)
                for t in ["Харківський національний університет імені В.Н. Каразіна",
                          "Освітня компонента «Нейронні мережі»", "",
                          "Виконав: студент групи ________   ______________________",
                          "Перевірив: ______________________"]:
                    p = doc.add_paragraph()
                    p.alignment = WD_ALIGN_PARAGRAPH.CENTER
                    p.paragraph_format.space_after = Pt(0)
                    add_inline(p, t)
                doc.add_paragraph()
            else:
                h = doc.add_heading(level=min(level - 1, 3))
                add_inline(h, m.group(2), base_bold=True)
            i += 1
            continue

        # ---- формула
        if s == "@@FORMULA@@":
            p = doc.add_paragraph()
            p.alignment = WD_ALIGN_PARAGRAPH.CENTER
            p._p.append(parse_xml(omath_para(next(formulas))))
            i += 1
            continue

        # ---- рисунок
        m = re.match(r"^!\[([^\]]*)\]\(([^)]*)\)$", s)
        if m:
            path = os.path.join(HERE, m.group(2))
            w_px, h_px = Image.open(path).size
            max_h = 22.0 if h_px > w_px else 11.5
            width = min(TEXT_WIDTH_CM - 0.5, max_h * w_px / h_px)
            p = doc.add_paragraph()
            p.alignment = WD_ALIGN_PARAGRAPH.CENTER
            p.paragraph_format.keep_with_next = True
            p.paragraph_format.space_before = Pt(6)
            p.add_run().add_picture(path, width=Cm(width))
            i += 1
            continue

        # ---- підпис рисунка
        if re.match(r"^\*Рис\..*\*$", s):
            p = doc.add_paragraph()
            p.alignment = WD_ALIGN_PARAGRAPH.CENTER
            p.paragraph_format.space_after = Pt(10)
            add_inline(p, s[1:-1], size=12, base_italic=True)
            i += 1
            continue

        # ---- таблиця
        if s.startswith("|"):
            rows = []
            while i < len(lines) and lines[i].strip().startswith("|"):
                cells = split_row(lines[i])
                if not all(re.match(r"^:?-+:?$", c) for c in cells):
                    rows.append(cells)
                i += 1
            ncol = len(rows[0])
            t = doc.add_table(rows=len(rows), cols=ncol)
            t.style = "Table Grid"
            t.alignment = WD_TABLE_ALIGNMENT.CENTER
            # явні межі таблиці (не лише через стиль)
            borders = "".join('<w:%s w:val="single" w:sz="4" w:space="0" w:color="808080"/>' % b
                              for b in ("top", "left", "bottom", "right", "insideH", "insideV"))
            t._tbl.tblPr.append(parse_xml("<w:tblBorders %s>%s</w:tblBorders>"
                                          % (nsdecls("w"), borders)))
            for ri, row in enumerate(rows):
                for ci in range(ncol):
                    cell = t.cell(ri, ci)
                    par = cell.paragraphs[0]
                    par.paragraph_format.space_after = Pt(0)
                    par.paragraph_format.line_spacing = 1.0
                    par.alignment = (WD_ALIGN_PARAGRAPH.LEFT if ci == 0 and ri > 0
                                     else WD_ALIGN_PARAGRAPH.CENTER)
                    add_inline(par, row[ci] if ci < len(row) else "", size=12,
                               base_bold=(ri == 0))
                    if ri == 0:
                        shade(cell, "E7E7E7")
            # заголовок таблиці повторюється на новій сторінці
            trpr = t.rows[0]._tr.get_or_add_trPr()
            trpr.append(parse_xml("<w:tblHeader %s/>" % nsdecls("w")))
            doc.add_paragraph().paragraph_format.space_after = Pt(0)
            continue

        # ---- списки
        m = re.match(r"^( *)(- |\d+\. )(.*)$", line)
        if m:
            indent, marker, text = len(m.group(1)), m.group(2), m.group(3)
            if marker == "- ":
                nested = indent >= 2
                p = doc.add_paragraph(style="List Bullet 2" if nested else "List Bullet")
                p.paragraph_format.left_indent = Cm(1.6 if nested else 1.0)
                p.paragraph_format.first_line_indent = Cm(-0.6)
                add_inline(p, text)
            else:
                p = doc.add_paragraph()
                p.paragraph_format.left_indent = Cm(1.0)
                p.paragraph_format.first_line_indent = Cm(-0.6)
                add_inline(p, marker + text)
            p.alignment = WD_ALIGN_PARAGRAPH.JUSTIFY
            p.paragraph_format.space_after = Pt(3)
            i += 1
            continue

        # ---- звичайний абзац
        p = doc.add_paragraph()
        p.alignment = WD_ALIGN_PARAGRAPH.JUSTIFY
        p.paragraph_format.first_line_indent = Cm(1.25)
        if s.endswith(":"):
            p.paragraph_format.keep_with_next = True
        add_inline(p, s)
        i += 1

    assert next(formulas, None) is None, "не всі формули використано"
    doc.core_properties.title = "Звіт з лабораторної роботи №6 — Нейронна мережа Хопфілда"
    doc.core_properties.author = ""
    doc.save(OUT)
    print("DOCX збережено:", OUT)


if __name__ == "__main__":
    build()
