"""
Compiles `docs/FDS_Submission_Report.md` into the official BITS Pilani Dubai Campus
CS F320 Foundation of Data Science submission format:
  - Cover Page: Institution header, official BITS Pilani Dubai Campus logo (`docs/bits_logo.png`),
    course header (`CS F320 FOUNDATION OF DATA SCIENCE`, `FIRST SEMESTER 2026-2027`),
    report title, and Group Members (NAME / BITS ID).
  - Content Formatting (exact match to sample template):
      * Font style: Times New Roman (whole document)
      * Title: 18pt, bold, center alignment
      * Main Section Headings (1., 2., 3., 4.): 14pt, bold
      * Sub Titles (1.1, 1.2, ...): 12pt, bold
      * Body text: 12pt, line spacing 1.15, justified alignment
  - Outputs:
      * `docs/FDS_Submission_Report.html`
      * `FDS_Submission_Report.pdf` (workspace root)
      * `docs/FDS_Submission_Report.pdf` (synced copy)
"""

from __future__ import annotations

import base64
from pathlib import Path
import re
import shutil
import subprocess
import sys

ROOT_DIR = Path(__file__).resolve().parent.parent
MD_PATH = ROOT_DIR / "docs" / "FDS_Submission_Report.md"
HTML_PATH = ROOT_DIR / "docs" / "FDS_Submission_Report.html"
PDF_PATH = ROOT_DIR / "FDS_Submission_Report.pdf"
PDF_DOCS_COPY = ROOT_DIR / "docs" / "FDS_Submission_Report.pdf"
LOGO_PATH = ROOT_DIR / "docs" / "bits_logo.png"
FIG_DIR = ROOT_DIR / "results" / "figures"

# Edit your 4 BITS IDs below and re-run `python docs/build_bits_report.py`
GROUP_MEMBERS = [
    ("Abhishekh Verma", "[INSERT BITS ID]"),
    ("Bhavya Sri Chinnamsetty", "[INSERT BITS ID]"),
    ("Vrushank Tipnis", "[INSERT BITS ID]"),
    ("Kapish Roy", "[INSERT BITS ID]"),
]

# Reuse the proven offline LaTeX-to-HTML helper from build_report_pdf.py
sys.path.insert(0, str(ROOT_DIR / "docs"))
from build_report_pdf import latex_to_html_math as _base_latex_to_html_math  # noqa: E402


def latex_to_html_math(tex: str) -> str:
    s = tex.replace(r"\dagger", "&dagger;").replace(r"\text{tr}", "tr").replace(r"\text{sign}", "sign")
    s = _base_latex_to_html_math(s)
    s = s.replace(r"\dagger", "&dagger;")
    return s


def encode_image_b64(path: Path) -> str:
    data = path.read_bytes()
    b64 = base64.b64encode(data).decode("ascii")
    return f"data:image/png;base64,{b64}"


def format_inline_md(text: str) -> str:
    def _repl_inline_math(m: re.Match) -> str:
        return f'<span class="math-inline">{latex_to_html_math(m.group(1))}</span>'

    text = re.sub(r"\$([^\$]+)\$", _repl_inline_math, text)
    text = re.sub(r"\*\*([^\*]+)\*\*", r"<strong>\1</strong>", text)
    text = re.sub(r"\*([^\*]+)\*", r"<em>\1</em>", text)
    text = re.sub(r"`([^`]+)`", r"<code>\1</code>", text)
    return text


def convert_markdown_to_html(md_text: str) -> tuple[str, str]:
    lines = md_text.splitlines()
    html_out = []
    report_title = "Constrained Graph Kinematics: Biomechanical Range-of-Motion for Occluded Hand Gesture Telemetry"
    in_list = None
    in_table = False
    table_rows = []
    i = 0
    n = len(lines)

    def _flush_list():
        nonlocal in_list
        if in_list == "ul":
            html_out.append("</ul>")
        elif in_list == "ol":
            html_out.append("</ol>")
        in_list = None

    def _flush_table():
        nonlocal in_table, table_rows
        if not in_table or not table_rows:
            in_table = False
            table_rows = []
            return
        col_count = len(table_rows[0])
        tbl_cls = "wide-table" if col_count >= 8 else "std-table"
        html_out.append(f'<div class="table-wrap"><table class="{tbl_cls}">')
        header = table_rows[0]
        html_out.append("<thead><tr>")
        for cell in header:
            html_out.append(f"<th>{format_inline_md(cell.strip())}</th>")
        html_out.append("</tr></thead><tbody>")
        for row in table_rows[2:]:
            html_out.append("<tr>")
            for cell in row:
                html_out.append(f"<td>{format_inline_md(cell.strip())}</td>")
            html_out.append("</tr>")
        html_out.append("</tbody></table></div>")
        in_table = False
        table_rows = []

    while i < n:
        line = lines[i]
        stripped = line.strip()

        # Fenced code block ``` ... ```
        if stripped.startswith("```"):
            _flush_list()
            _flush_table()
            code_lines = []
            i += 1
            while i < n and not lines[i].strip().startswith("```"):
                code_lines.append(lines[i])
                i += 1
            if i < n:
                i += 1
            escaped = (
                "\n".join(code_lines)
                .replace("&", "&amp;")
                .replace("<", "&lt;")
                .replace(">", "&gt;")
            )
            html_out.append(f'<pre class="algo-box"><code>{escaped}</code></pre>')
            continue

        # Display math $$ ... $$
        if stripped.startswith("$$"):
            _flush_list()
            _flush_table()
            if stripped.endswith("$$") and len(stripped) > 4:
                math_body = stripped[2:-2]
                html_out.append(f'<div class="math-block">{latex_to_html_math(math_body)}</div>')
                i += 1
                continue
            math_lines = [stripped[2:]]
            i += 1
            while i < n and not lines[i].strip().endswith("$$"):
                math_lines.append(lines[i])
                i += 1
            if i < n:
                math_lines.append(lines[i].strip()[:-2])
                i += 1
            html_out.append(f'<div class="math-block">{latex_to_html_math(" ".join(math_lines))}</div>')
            continue

        # Tables
        if stripped.startswith("|") and stripped.endswith("|"):
            _flush_list()
            in_table = True
            table_rows.append(stripped[1:-1].split("|"))
            i += 1
            continue
        elif in_table:
            _flush_table()

        # Horizontal rule (skip visual line breaks between sections to keep flow clean)
        if stripped == "---":
            _flush_list()
            i += 1
            continue

        # Image ![caption](path)
        img_match = re.match(r"^!\[([^\]]*)\]\(([^\)]+)\)$", stripped)
        if img_match:
            _flush_list()
            caption = format_inline_md(img_match.group(1))
            img_rel = img_match.group(2)
            cand = FIG_DIR / Path(img_rel).name
            if not cand.exists():
                cand = (MD_PATH.parent / img_rel).resolve()
            b64 = encode_image_b64(cand)
            html_out.append(
                f'<figure class="fig-box">'
                f'<img src="{b64}" alt="{img_match.group(1)}"/>'
                f'<figcaption>{caption}</figcaption>'
                f"</figure>"
            )
            i += 1
            continue

        # Headings
        if stripped.startswith("# "):
            _flush_list()
            report_title = stripped[2:].strip()
            html_out.append(f'<h1 class="doc-title">{format_inline_md(report_title)}</h1>')
            i += 1
            continue
        if stripped.startswith("## "):
            _flush_list()
            html_out.append(f'<h2 class="sec-heading">{format_inline_md(stripped[3:].strip())}</h2>')
            i += 1
            continue
        if stripped.startswith("### "):
            _flush_list()
            html_out.append(f'<h3 class="sub-title">{format_inline_md(stripped[4:].strip())}</h3>')
            i += 1
            continue

        # Ordered list
        ol_match = re.match(r"^(\d+)\.\s+(.*)$", stripped)
        if ol_match:
            if in_list != "ol":
                _flush_list()
                html_out.append("<ol>")
                in_list = "ol"
            html_out.append(f"<li>{format_inline_md(ol_match.group(2))}</li>")
            i += 1
            continue

        # Unordered list
        if stripped.startswith("* ") or stripped.startswith("- "):
            if in_list != "ul":
                _flush_list()
                html_out.append("<ul>")
                in_list = "ul"
            html_out.append(f"<li>{format_inline_md(stripped[2:].strip())}</li>")
            i += 1
            continue

        # Blank line
        if not stripped:
            _flush_list()
            i += 1
            continue

        # Table caption paragraph (*Table N: ...*)
        if stripped.startswith("*Table ") and stripped.endswith("*"):
            _flush_list()
            html_out.append(f'<p class="table-caption">{format_inline_md(stripped)}</p>')
            i += 1
            continue

        # Reference item ([1] ...)
        if re.match(r"^\[\d+\]\s+", stripped):
            _flush_list()
            html_out.append(f'<p class="ref-item">{format_inline_md(stripped)}</p>')
            i += 1
            continue

        # Regular paragraph
        _flush_list()
        para_lines = [stripped]
        i += 1
        while i < n:
            nxt = lines[i].strip()
            if (
                not nxt
                or nxt.startswith("#")
                or nxt.startswith("|")
                or nxt.startswith("```")
                or nxt.startswith("$$")
                or nxt.startswith("![")
                or nxt.startswith("* ")
                or nxt.startswith("- ")
                or nxt == "---"
                or re.match(r"^\d+\.\s+", nxt)
                or re.match(r"^\[\d+\]\s+", nxt)
            ):
                break
            para_lines.append(nxt)
            i += 1
        html_out.append(f'<p>{format_inline_md(" ".join(para_lines))}</p>')

    _flush_list()
    _flush_table()
    return report_title, "\n".join(html_out)


def build_cover_page_html(report_title: str) -> str:
    logo_html = ""
    if LOGO_PATH.exists():
        logo_html = f'<div class="cover-logo"><img src="{encode_image_b64(LOGO_PATH)}" alt="BITS Pilani Dubai Campus Logo"/></div>'

    member_rows = []
    for name, bits_id in GROUP_MEMBERS:
        member_rows.append(
            f'<div class="member-block">'
            f'<div class="member-line"><strong>NAME:</strong> {name}</div>'
            f'<div class="member-line"><strong>BITS ID:</strong> {bits_id}</div>'
            f"</div>"
        )
    members_html = "\n".join(member_rows)

    return f"""
    <section class="cover-page">
      <div class="cover-inst">Birla Institute of Technology and Science Pilani, Dubai Campus</div>
      <div class="cover-inst">Dubai International Academic City</div>
      {logo_html}
      <div class="cover-course">CS F320 FOUNDATION OF DATA SCIENCE</div>
      <div class="cover-sem">FIRST SEMESTER 2026-2027</div>
      <div class="cover-report-label">PROJECT REPORT</div>
      <div class="cover-title">{report_title}</div>
      <div class="cover-members">
        <div class="members-header">Group members:</div>
        <div class="members-grid">
          {members_html}
        </div>
      </div>
      <div class="cover-footer">Submission Date: 7th December 2026</div>
    </section>
    """


def build_full_html(report_title: str, body_html: str) -> str:
    cover_html = build_cover_page_html(report_title)
    return f"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="utf-8"/>
<title>{report_title}</title>
<style>
  @page {{
    size: A4 portrait;
    margin: 22mm 20mm 22mm 20mm;
  }}
  @page :first {{
    margin: 20mm 20mm 20mm 20mm;
  }}

  * {{
    box-sizing: border-box;
  }}

  html, body {{
    margin: 0;
    padding: 0;
    font-family: "Times New Roman", Times, serif;
    font-size: 12pt;
    line-height: 1.15;
    color: #111111;
    background: #ffffff;
  }}

  /* Cover Page (matches BITS Pilani Dubai Campus sample template) */
  .cover-page {{
    page-break-after: always;
    display: flex;
    flex-direction: column;
    align-items: center;
    text-align: center;
    min-height: 252mm;
    padding-top: 6mm;
  }}
  .cover-inst {{
    font-size: 16pt;
    font-weight: bold;
    line-height: 1.3;
    color: #000000;
  }}
  .cover-logo {{
    margin: 12mm 0 10mm 0;
  }}
  .cover-logo img {{
    width: 46mm;
    height: auto;
  }}
  .cover-course {{
    font-size: 14pt;
    font-weight: normal;
    letter-spacing: 0.02em;
    margin-top: 2mm;
  }}
  .cover-sem {{
    font-size: 14pt;
    font-weight: normal;
    margin-top: 2mm;
  }}
  .cover-report-label {{
    font-size: 12pt;
    font-weight: bold;
    letter-spacing: 0.08em;
    margin-top: 12mm;
    color: #333333;
  }}
  .cover-title {{
    font-size: 18pt;
    font-weight: bold;
    line-height: 1.25;
    margin: 4mm 6mm 14mm 6mm;
    text-align: center;
    color: #000000;
  }}
  .cover-members {{
    width: 100%;
    text-align: left;
    margin-top: 4mm;
    padding: 0 12mm;
  }}
  .members-header {{
    font-size: 16pt;
    font-weight: normal;
    margin-bottom: 5mm;
  }}
  .members-grid {{
    display: grid;
    grid-template-columns: 1fr 1fr;
    column-gap: 10mm;
    row-gap: 5mm;
  }}
  .member-block {{
    border: 1px solid #d1d5db;
    border-radius: 3px;
    padding: 3.5mm 4.5mm;
    background: #fafafa;
  }}
  .member-line {{
    font-size: 12.5pt;
    line-height: 1.35;
  }}
  .cover-footer {{
    margin-top: auto;
    font-size: 12pt;
    color: #333333;
    padding-bottom: 4mm;
  }}

  /* Main Content Styling (exact sample format rules) */
  .doc-content {{
    width: 100%;
  }}
  h1.doc-title {{
    font-size: 18pt;
    font-weight: bold;
    text-align: center;
    line-height: 1.2;
    margin: 0 0 12pt 0;
    color: #000000;
  }}
  h2.sec-heading {{
    font-size: 14pt;
    font-weight: bold;
    text-align: left;
    line-height: 1.2;
    margin: 16pt 0 7pt 0;
    padding-bottom: 2pt;
    border-bottom: 0.8pt solid #444444;
    page-break-after: avoid;
  }}
  h3.sub-title {{
    font-size: 12pt;
    font-weight: bold;
    text-align: left;
    line-height: 1.15;
    margin: 12pt 0 5pt 0;
    page-break-after: avoid;
  }}
  p {{
    font-size: 12pt;
    line-height: 1.15;
    text-align: justify;
    margin: 0 0 8pt 0;
    orphans: 3;
    widows: 3;
  }}
  ol, ul {{
    margin: 4pt 0 9pt 0;
    padding-left: 20pt;
  }}
  li {{
    font-size: 12pt;
    line-height: 1.15;
    text-align: justify;
    margin-bottom: 4pt;
  }}
  code {{
    font-family: "Times New Roman", Times, serif;
    font-size: 11pt;
    background: #f3f4f6;
    padding: 0 2.5pt;
    border-radius: 2pt;
  }}

  /* Equations */
  .math-block {{
    display: flex;
    align-items: center;
    justify-content: center;
    position: relative;
    margin: 8pt 0 9pt 0;
    padding: 4pt 26pt;
    font-size: 11pt;
    line-height: 1.25;
    page-break-inside: avoid;
  }}
  .eq-tag {{
    position: absolute;
    right: 0;
    font-size: 11pt;
  }}
  .math-inline {{
    font-size: 11.5pt;
  }}
  .frac {{
    display: inline-flex;
    flex-direction: column;
    align-items: center;
    vertical-align: middle;
    margin: 0 2pt;
    font-size: 0.9em;
  }}
  .frac-num {{
    border-bottom: 0.7pt solid #111;
    padding: 0 2pt 1pt 2pt;
    line-height: 1.05;
  }}
  .frac-den {{
    padding: 1pt 2pt 0 2pt;
    line-height: 1.05;
  }}
  .cases-brace {{
    font-size: 22pt;
    vertical-align: middle;
    margin-right: 3pt;
  }}
  .cases-table {{
    display: inline-table;
    vertical-align: middle;
    border-collapse: collapse;
    width: auto !important;
  }}
  .cases-table td {{
    border: none !important;
    padding: 1pt 5pt !important;
    text-align: left !important;
    font-size: 10.5pt !important;
  }}
  .sqrt-bar {{
    border-top: 0.7pt solid #111;
    padding-top: 1pt;
  }}

  /* Algorithm Pseudocode Boxes */
  pre.algo-box {{
    font-family: "Courier New", Courier, monospace;
    font-size: 8.4pt;
    line-height: 1.28;
    background: #f8f9fa;
    border: 0.8pt solid #9ca3af;
    border-left: 2.5pt solid #1f2937;
    padding: 7pt 9pt;
    margin: 8pt 0 10pt 0;
    white-space: pre-wrap;
    word-break: break-word;
    page-break-inside: avoid;
  }}
  pre.algo-box code {{
    font-family: "Courier New", Courier, monospace;
    font-size: 8.4pt;
    background: transparent;
    padding: 0;
  }}

  /* Tables */
  .table-wrap {{
    margin: 8pt 0 4pt 0;
    width: 100%;
    page-break-inside: avoid;
  }}
  table {{
    width: 100%;
    border-collapse: collapse;
    font-family: "Times New Roman", Times, serif;
  }}
  table.std-table th, table.std-table td {{
    font-size: 9.2pt;
    line-height: 1.15;
    border: 0.6pt solid #6b7280;
    padding: 3.5pt 4.5pt;
    text-align: left;
    vertical-align: middle;
  }}
  table.wide-table th, table.wide-table td {{
    font-size: 7.4pt;
    line-height: 1.12;
    border: 0.55pt solid #6b7280;
    padding: 2.3pt 2.8pt;
    text-align: center;
    vertical-align: middle;
    word-break: break-word;
  }}
  table.wide-table td:first-child, table.wide-table td:nth-child(2),
  table.wide-table th:first-child, table.wide-table th:nth-child(2) {{
    text-align: left;
  }}
  th {{
    background: #eceff3;
    font-weight: bold;
    color: #000000;
  }}
  tr:nth-child(even) td {{
    background: #fafafa;
  }}
  p.table-caption {{
    font-size: 10pt;
    line-height: 1.15;
    text-align: justify;
    font-style: italic;
    margin: 2pt 0 10pt 0;
    color: #222222;
  }}

  /* Figures */
  figure.fig-box {{
    margin: 7pt 0 8pt 0;
    text-align: center;
    page-break-inside: avoid;
  }}
  figure.fig-box img {{
    max-width: 95%;
    max-height: 88mm;
    width: auto;
    height: auto;
    border: 0.5pt solid #d1d5db;
    padding: 2pt;
    background: #ffffff;
  }}
  figure.fig-box figcaption {{
    font-size: 10pt;
    line-height: 1.15;
    font-style: italic;
    text-align: center;
    margin-top: 4pt;
    color: #222222;
  }}

  /* References */
  p.ref-item {{
    font-size: 10.5pt;
    line-height: 1.15;
    text-align: justify;
    padding-left: 20pt;
    text-indent: -20pt;
    margin: 0 0 4.5pt 0;
  }}
</style>
</head>
<body>
{cover_html}
<main class="doc-content">
{body_html}
</main>
</body>
</html>
"""


def find_browser() -> str:
    candidates = [
        r"C:\Program Files (x86)\Microsoft\Edge\Application\msedge.exe",
        r"C:\Program Files\Microsoft\Edge\Application\msedge.exe",
        r"C:\Program Files\Google\Chrome\Application\chrome.exe",
        shutil.which("msedge") or "",
        shutil.which("chrome") or "",
    ]
    for c in candidates:
        if c and Path(c).exists():
            return c
    raise FileNotFoundError("Microsoft Edge or Chrome not found for headless PDF rendering.")


def main() -> None:
    md_text = MD_PATH.read_text(encoding="utf-8")
    report_title, body_html = convert_markdown_to_html(md_text)
    full_html = build_full_html(report_title, body_html)
    HTML_PATH.write_text(full_html, encoding="utf-8")
    print(f"Wrote BITS-formatted HTML -> {HTML_PATH} ({HTML_PATH.stat().st_size / 1024:.1f} KB)")

    browser = find_browser()
    cmd = [
        browser,
        "--headless=new",
        "--disable-gpu",
        "--no-pdf-header-footer",
        f"--print-to-pdf={PDF_PATH}",
        HTML_PATH.as_uri(),
    ]
    subprocess.run(cmd, check=True, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    shutil.copy2(PDF_PATH, PDF_DOCS_COPY)

    pdf_bytes = PDF_PATH.read_bytes()
    page_count = len(re.findall(rb"/Type\s*/Page\b", pdf_bytes))
    print(f"Compiled BITS-formatted PDF -> {PDF_PATH} ({len(pdf_bytes) / 1024:.1f} KB, {page_count} total pages = 1 cover + {page_count - 1} content pages)")


if __name__ == "__main__":
    main()
