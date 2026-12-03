"""
Збирає PDF-версію звіту: report.md -> report.html -> report.pdf.

Формули LaTeX ($$…$$) замінюються на HTML-верстку, бо LaTeX/pandoc не
встановлено; PDF друкується headless-браузером Google Chrome.

Запуск: .venv/bin/python build_pdf.py
"""
import os
import re
import subprocess

import markdown

HERE = os.path.dirname(os.path.abspath(__file__))
SRC = os.path.join(HERE, "report.md")
HTML = os.path.join(HERE, "report.html")
PDF = os.path.join(HERE, "report.pdf")
CHROME = "/Applications/Google Chrome.app/Contents/MacOS/Google Chrome"

# HTML-верстка формул у порядку їх появи у звіті
FORMULAS = [
    # (4.1)–(4.2): функція Sign двох змінних
    """<div class="formula">
<i>U</i><sub>вих.<i>i</i></sub>(<i>t</i>) =
<span class="brace">{</span>
<table class="cases">
<tr><td>1,</td><td>Σ<sub><i>j</i></sub> <i>w<sub>ji</sub></i><i>U</i><sub>вих.<i>j</i></sub>(<i>t</i>−1) − θ<sub><i>i</i></sub> &gt; 0,</td></tr>
<tr><td>−1,</td><td>Σ<sub><i>j</i></sub> <i>w<sub>ji</sub></i><i>U</i><sub>вих.<i>j</i></sub>(<i>t</i>−1) − θ<sub><i>i</i></sub> &lt; 0,</td></tr>
<tr><td><i>U</i><sub>вих.<i>i</i></sub>(<i>t</i>−1),</td><td>Σ<sub><i>j</i></sub> <i>w<sub>ji</sub></i><i>U</i><sub>вих.<i>j</i></sub>(<i>t</i>−1) − θ<sub><i>i</i></sub> = 0.</td></tr>
</table></div>""",
    # (4.10): правило Хебба
    """<div class="formula"><i>w<sub>ij</sub></i> = Σ<sub><i>k</i>=1</sub><sup>3</sup>
<i>s<sub>i</sub><sup>k</sup></i><i>s<sub>j</sub><sup>k</sup></i>,&emsp;
<i>w<sub>ij</sub></i> = <i>w<sub>ji</sub></i>,&emsp; <i>w<sub>ii</sub></i> = 0.</div>""",
    # перехресна завада
    """<div class="formula"><i>h<sub>i</sub></i> = Σ<sub><i>j</i></sub> <i>w<sub>ij</sub></i><i>s<sub>j</sub></i><sup>1</sup>
= (<i>n</i> − 1)<i>s<sub>i</sub></i><sup>1</sup> +
Σ<sub><i>k</i>≠1</sub> <i>s<sub>i</sub><sup>k</sup></i>(<i>S<sup>k</sup></i>·<i>S</i><sup>1</sup>
− <i>s<sub>i</sub><sup>k</sup></i><i>s<sub>i</sub></i><sup>1</sup>)</div>""",
]

CSS = """
@page { size: A4; margin: 18mm 17mm 18mm 20mm; }
body { font-family: "Times New Roman", Times, serif; font-size: 12.5pt;
       line-height: 1.4; color: #111; }
h1 { text-align: center; font-size: 19pt; margin: 0 0 4mm; }
h2 { font-size: 15pt; margin-top: 7mm; border-bottom: 1px solid #999; padding-bottom: 1mm;
     break-after: avoid; }
h3 { font-size: 13.5pt; margin-top: 6mm; break-after: avoid; }
h4 { font-size: 12.5pt; margin-top: 5mm; break-after: avoid; }
p, li { text-align: justify; }
table { border-collapse: collapse; margin: 3mm auto; font-size: 11pt; break-inside: avoid; }
th, td { border: 1px solid #888; padding: 1.2mm 2.5mm; text-align: center; }
th { background: #eee; }
td:first-child { text-align: left; }
img { display: block; margin: 3mm auto 1mm; max-width: 100%; max-height: 120mm;
      break-inside: avoid; }
p:has(> img) { break-inside: avoid; break-after: avoid; margin-bottom: 0; }
p > em:only-child { display: block; text-align: center; font-size: 10.5pt; color: #333; }
code { font-family: Menlo, monospace; font-size: 10pt; background: #f2f2f2; padding: 0 1mm; }
.formula { text-align: center; margin: 4mm 0; font-size: 13pt; break-inside: avoid; }
.formula .brace { font-size: 44pt; vertical-align: middle; font-weight: 200; }
.formula table.cases { display: inline-table; vertical-align: middle; margin: 0;
                       font-size: 12.5pt; }
.formula table.cases td { border: none; padding: 0.5mm 2mm; text-align: left; }
.meta { text-align: center; margin-bottom: 8mm; font-size: 12pt; color: #222; }
.fig-tall img { max-height: 235mm; }
"""

HEADER = """<div class="meta">
Харківський національний університет імені В.Н. Каразіна<br>
Освітня компонента «Нейронні мережі»<br><br>
Виконав: студент групи ________ &emsp; ______________________<br>
Перевірив: ______________________
</div>"""


def main():
    md = open(SRC, encoding="utf-8").read()

    # формули $$…$$ -> заглушки (щоб markdown їх не зіпсував)
    blocks = re.findall(r"\$\$(.+?)\$\$", md, flags=re.S)
    assert len(blocks) == len(FORMULAS), "кількість формул у report.md змінилась"
    for i in range(len(blocks)):
        md = re.sub(r"\$\$(.+?)\$\$", "FORMULA%dPLACEHOLDER" % i, md, count=1, flags=re.S)

    body = markdown.markdown(md, extensions=["tables"])
    for i, f in enumerate(FORMULAS):
        body = body.replace("<p>FORMULA%dPLACEHOLDER</p>" % i, f)
        body = body.replace("FORMULA%dPLACEHOLDER" % i, f)

    # шапка після заголовка першого рівня
    body = body.replace("</h1>", "</h1>\n" + HEADER, 1)
    # високий рисунок зі спотвореннями — дозволяємо займати майже всю сторінку
    body = body.replace('<p><img alt="Інші спотворення"',
                        '<p class="fig-tall"><img alt="Інші спотворення"')

    html = ("<!DOCTYPE html><html lang='uk'><head><meta charset='utf-8'>"
            "<title>Звіт ЛР №6 — Мережа Хопфілда</title><style>%s</style></head>"
            "<body>%s</body></html>" % (CSS, body))
    with open(HTML, "w", encoding="utf-8") as f:
        f.write(html)

    subprocess.run([CHROME, "--headless=new", "--disable-gpu", "--no-pdf-header-footer",
                    "--print-to-pdf=" + PDF, "file://" + HTML],
                   check=True, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    print("PDF збережено:", PDF)


if __name__ == "__main__":
    main()
