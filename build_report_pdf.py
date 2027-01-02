"""Compila `results/report.md` in `report.pdf` con impaginazione accademica e metadati puliti."""

from __future__ import annotations

import os
import re
import shutil
import subprocess
import tempfile
from pathlib import Path

import markdown
from pypdf import PdfReader, PdfWriter


BROWSER_CANDIDATES = [
    r"C:\Program Files\Google\Chrome\Application\chrome.exe",
    r"C:\Program Files (x86)\Microsoft\Edge\Application\msedge.exe",
    r"C:\Program Files\Microsoft\Edge\Application\msedge.exe",
    shutil.which("google-chrome") or "",
    shutil.which("chromium") or "",
    shutil.which("chromium-browser") or "",
    shutil.which("chrome") or "",
    shutil.which("msedge") or "",
]


CSS_TEMPLATE = """
@page {
    size: A4;
    margin: 18mm 17mm 19mm 17mm;
    @top-right {
        content: "Traccia A45: Identificazione di proteine atipiche (Dataset UCI Ecoli)";
        font-family: "Liberation Sans", "DejaVu Sans", Arial, sans-serif;
        font-size: 7.5pt;
        color: #6b7280;
    }
    @bottom-center {
        content: "Pagina " counter(page) " di " counter(pages);
        font-family: "Liberation Sans", "DejaVu Sans", Arial, sans-serif;
        font-size: 7.8pt;
        color: #6b7280;
    }
}
@page :first {
    @top-right { content: none; }
}
* { box-sizing: border-box; }
body {
    font-family: "Liberation Sans", "DejaVu Sans", Arial, sans-serif;
    font-size: 9.3pt;
    line-height: 1.44;
    color: #1f2937;
    margin: 0;
    padding: 0;
}
.header-banner {
    border-bottom: 1.8px solid #2b5c8f;
    padding-bottom: 9px;
    margin-bottom: 12px;
}
.header-kicker {
    font-size: 7.8pt;
    font-weight: 700;
    letter-spacing: 0.08em;
    color: #2b5c8f;
    text-transform: uppercase;
    margin-bottom: 3px;
}
h1 {
    font-size: 16.5pt;
    line-height: 1.2;
    color: #0f172a;
    margin: 0 0 5px 0;
}
.subtitle {
    font-size: 9.4pt;
    font-style: italic;
    color: #475569;
    margin: 0 0 8px 0;
}
.meta-line {
    font-size: 8.3pt;
    color: #334155;
    margin: 2px 0;
}
.meta-line a {
    color: #2b5c8f;
    text-decoration: none;
}
h2 {
    font-size: 11.8pt;
    color: #1e3a5f;
    border-bottom: 0.8px solid #cbd5e1;
    padding-bottom: 2px;
    margin: 14px 0 6px 0;
    page-break-after: avoid;
    break-after: avoid;
}
h3 {
    font-size: 9.9pt;
    color: #1f2937;
    margin: 10px 0 4px 0;
    page-break-after: avoid;
    break-after: avoid;
}
p {
    margin: 0 0 6.5px 0;
    text-align: justify;
}
ul, ol {
    margin: 4px 0 8px 0;
    padding-left: 18px;
}
li {
    margin-bottom: 3px;
    text-align: justify;
}
code {
    font-family: "DejaVu Sans Mono", Consolas, monospace;
    font-size: 8.3pt;
    background: #f1f5f9;
    padding: 0.5px 3px;
    border-radius: 2px;
    color: #0f172a;
}
blockquote {
    margin: 8px 0 10px 0;
    padding: 8px 11px;
    background: #f8fafc;
    border-left: 3px solid #2b5c8f;
    font-size: 8.9pt;
    page-break-inside: avoid;
    break-inside: avoid;
}
blockquote p:last-child {
    margin-bottom: 0;
}
table {
    width: 100%;
    border-collapse: collapse;
    margin: 5px 0 9px 0;
    font-size: 7.9pt;
    line-height: 1.28;
    page-break-inside: auto;
}
table.keep-together {
    page-break-inside: avoid;
    break-inside: avoid;
}
thead {
    display: table-header-group;
}
tr {
    page-break-inside: avoid;
    break-inside: avoid;
}
th {
    background: #2b5c8f;
    color: #ffffff;
    font-weight: 600;
    text-align: left;
    padding: 4.2px 5.5px;
    border: 0.5px solid #2b5c8f;
}
th code {
    background: rgba(255, 255, 255, 0.16);
    color: #ffffff;
}
td {
    padding: 3.6px 5.5px;
    border-bottom: 0.5px solid #d1d5db;
    vertical-align: top;
}
td.nowrap, th.nowrap {
    white-space: nowrap;
}
tbody tr:nth-child(even) {
    background: #f8fafc;
}
.table-caption {
    font-size: 8.4pt;
    color: #334155;
    margin: 8px 0 3px 0;
    page-break-after: avoid;
    break-after: avoid;
}
.table-note {
    font-size: 7.8pt;
    color: #475569;
    font-style: italic;
    margin: -5px 0 8px 0;
}
figure {
    margin: 8px 0 10px 0;
    text-align: center;
    page-break-inside: avoid;
    break-inside: avoid;
}
figure img {
    max-width: 100%;
    max-height: 82mm;
    width: auto;
    height: auto;
    display: block;
    margin: 0 auto 4px auto;
}
figcaption {
    font-size: 8.0pt;
    color: #475569;
    font-style: italic;
    text-align: left;
    line-height: 1.32;
}
.references-section {
    page-break-before: always;
    break-before: page;
}
.references-section ol li {
    font-size: 8.6pt;
    margin-bottom: 5px;
    text-align: left;
}
"""


def find_browser() -> str:
    for cand in BROWSER_CANDIDATES:
        if cand and os.path.exists(cand):
            return cand
    raise FileNotFoundError(
        "Nessun browser Chromium/Edge trovato per generare il PDF da HTML."
    )


def inline_math_to_html(text: str) -> str:
    """Converte le espressioni matematiche inline essenziali in HTML pulito."""
    replacements = {
        r"$H_1$": "<i>H</i><sub>1</sub>",
        r"$H_0$": "<i>H</i><sub>0</sub>",
        r"$N = 336$": "<i>N</i> = 336",
        r"$N = 332$": "<i>N</i> = 332",
        r"$N = 327$": "<i>N</i> = 327",
        r"$N=332$": "<i>N</i> = 332",
        r"$n \ge 5$": "<i>n</i> &ge; 5",
        r"$n \ge 10$": "<i>n</i> &ge; 10",
        r"$n \ge 20$": "<i>n</i> &ge; 20",
        r"$n < 5$": "<i>n</i> &lt; 5",
        r"$5 \le n < 10$": "5 &le; <i>n</i> &lt; 10",
        r"$n_{\text{train}} = 1$": "<i>n</i><sub>train</sub> = 1",
        r"$\mu_c^{(\text{train})}$": "&mu;<sub>c</sub><sup>(train)</sup>",
        r"$d_i = \|z_i - \mu_{y_i}^{(\text{train})}\|_2$": "<i>d</i><sub>i</sub> = &Vert;<i>z</i><sub>i</sub> &minus; &mu;<sub><i>y</i><sub>i</sub></sub><sup>(train)</sup>&Vert;<sub>2</sub>",
        r"$z$-score": "<i>z</i>-score",
        r"$\alpha = 0.05$": "&alpha; = 0.05",
        r"$m = 5$": "<i>m</i> = 5",
        r"$U = 8772$": "<i>U</i> = 8772",
        r"$r = 0.535$": "<i>r</i> = 0.535",
        r"$r = 0.809$": "<i>r</i> = 0.809",
        r"$r = 0.455$": "<i>r</i> = 0.455",
        r"$r = 0.397$": "<i>r</i> = 0.397",
        r"$\rho = 0.299$": "&rho; = 0.299",
        r"$\rho = 0.348$": "&rho; = 0.348",
        r"$\rho$": "&rho;",
        r"$p_{\text{Holm}} \le 0.0105$": "<i>p</i><sub>Holm</sub> &le; 0.0105",
        r"$p_{\text{Holm}} = 0.321$": "<i>p</i><sub>Holm</sub> = 0.321",
        r"$d \approx 3$": "<i>d</i> &approx; 3",
        r"$d \in [2.11, 6.42]$": "<i>d</i> &isin; [2.11, 6.42]",
        r"$d \in [0.21, 0.87]$": "<i>d</i> &isin; [0.21, 0.87]",
        r"$d = 16.78$": "<i>d</i> = 16.78",
        r"$d = 3.12$": "<i>d</i> = 3.12",
        r"$d_{\text{pred}} = 2.90$": "<i>d</i><sub>pred</sub> = 2.90",
        r"$d_{\text{pred}} = 1.75$": "<i>d</i><sub>pred</sub> = 1.75",
        r"$0.89$": "0.89",
        r"$6.42$": "6.42",
        r"$+6$": "+6",
        r"$> 0.5$": "&gt; 0.5",
        r"$> 1$": "&gt; 1",
        r"$[0, 1]$": "[0, 1]",
        r"$[2.00, 5.09]$": "[2.00, 5.09]",
        r"$[2.25, 7.59]$": "[2.25, 7.59]",
        r"$\text{AUC} = (r + 1)/2$": "AUC = (<i>r</i> + 1)/2",
    }
    for k, v in replacements.items():
        text = text.replace(k, v)

    # Notazione scientifica residua del tipo $p = 5.62 \times 10^{-8}$ o $3.65 \times 10^{-4}$
    text = re.sub(
        r"\$([^$]*?)\\times 10\^\{([^}]+)\}\$",
        lambda m: f"{m.group(1)}&times; 10<sup>{m.group(2)}</sup>",
        text,
    )
    text = re.sub(
        r"\$p < 10\^\{([^}]+)\}\$",
        lambda m: f"<i>p</i> &lt; 10<sup>{m.group(1)}</sup>",
        text,
    )
    text = re.sub(r"\$([^$]+)\$", r"<i>\1</i>", text)
    text = text.replace(" -> ", " &rarr; ").replace("n >= 10", "n &ge; 10")
    return text


def preprocess_markdown_to_html(md_text: str, results_dir: Path) -> str:
    """Trasforma `results/report.md` in HTML completo pronto per stampa PDF."""
    lines = md_text.splitlines()
    title = "Identificazione di proteine atipiche nel dataset UCI Ecoli"
    subtitle = ""
    meta_lines: list[str] = []
    body_start = 0

    for i, line in enumerate(lines):
        if line.startswith("# "):
            title = line[2:].strip()
        elif line.startswith("*") and line.endswith("*") and not subtitle and i <= 3:
            subtitle = line.strip("*")
        elif line.startswith("**Codice traccia:**") or line.startswith("**Repository GitHub:**"):
            meta_lines.append(line)
        elif line.strip() == "---":
            body_start = i + 1
            break

    # Tabella partecipanti (tra intestazione e ---)
    part_lines = [l for l in lines[:body_start] if l.startswith("|")]
    part_html = ""
    if part_lines:
        part_html = markdown.markdown("\n".join(part_lines), extensions=["tables"])

    body_md = "\n".join(lines[body_start:])
    body_md = inline_math_to_html(body_md)

    # Separa la sezione Riferimenti per metterla su pagina dedicata
    ref_marker = "## 6. Riferimenti"
    if ref_marker in body_md:
        main_md, ref_md = body_md.split(ref_marker, 1)
        ref_md = ref_marker + ref_md
    else:
        main_md, ref_md = body_md, ""

    def convert_block(block: str) -> str:
        html = markdown.markdown(block, extensions=["tables", "sane_lists"])
        # Converti immagini + didascalia in <figure><figcaption>
        fig_pattern = re.compile(
            r'<p><img alt="([^"]*)" src="([^"]+)"\s*/?>\s*<br\s*/?>\s*<em>(.*?)</em></p>',
            re.DOTALL,
        )

        def repl_fig(match: re.Match) -> str:
            alt, src, caption = match.group(1), match.group(2), match.group(3)
            img_path = (results_dir / src).resolve()
            img_uri = img_path.as_uri()
            return (
                f'<figure><img src="{img_uri}" alt="{alt}" />'
                f"<figcaption>{caption}</figcaption></figure>"
            )

        html = fig_pattern.sub(repl_fig, html)
        # Didascalie tabelle e note
        html = re.sub(
            r"<p><strong>(Tabella \d+\.)</strong>\s*<em>(.*?)</em></p>",
            r'<p class="table-caption"><strong>\1</strong> <em>\2</em></p>',
            html,
        )
        html = re.sub(
            r"<p><em>(Nota \(.*?)</em></p>",
            r'<p class="table-note">\1</p>',
            html,
            flags=re.DOTALL,
        )

        # Evita spezzamento su tabelle corte (fino a 9 righe nel corpo)
        def style_table(match: re.Match) -> str:
            tbl = match.group(0)
            tbody_match = re.search(r"<tbody>(.*?)</tbody>", tbl, re.DOTALL)
            n_rows = len(re.findall(r"<tr>", tbody_match.group(1))) if tbody_match else 0
            if n_rows <= 9:
                tbl = tbl.replace("<table>", '<table class="keep-together">', 1)

            # Evita a-capo scomodi in celle brevi con intervalli numerici, frecce o +/-
            def add_nowrap(td_match: re.Match) -> str:
                attrs, inner = td_match.group(1), td_match.group(2)
                plain = re.sub(r"<[^>]+>", "", inner).strip()
                if len(plain) <= 19 and (
                    re.match(r"^\d+\.\d+-\d+\.\d+$", plain)
                    or re.match(r"^\[.*\]$", plain)
                    or "&rarr;" in inner
                    or "±" in plain
                ):
                    return f'<td{attrs} class="nowrap">{inner}</td>'
                return td_match.group(0)

            tbl = re.sub(r"<td([^>]*)>(.*?)</td>", add_nowrap, tbl, flags=re.DOTALL)
            return tbl

        html = re.sub(r"<table>.*?</table>", style_table, html, flags=re.DOTALL)
        return html

    main_html = convert_block(main_md)
    ref_html = f'<div class="references-section">{convert_block(ref_md)}</div>' if ref_md else ""

    meta_html = "".join(
        f'<div class="meta-line">{markdown.markdown(m).removeprefix("<p>").removesuffix("</p>")}</div>'
        for m in meta_lines
    )

    return f"""<!DOCTYPE html>
<html lang="it">
<head>
<meta charset="utf-8" />
<title>{title}</title>
<style>{CSS_TEMPLATE}</style>
</head>
<body>
<div class="header-banner">
  <div class="header-kicker">Relazione Scientifica | Traccia A45</div>
  <h1>{title}</h1>
  {f'<p class="subtitle">{subtitle}</p>' if subtitle else ''}
  {meta_html}
  {part_html}
</div>
{main_html}
{ref_html}
</body>
</html>
"""


def sanitize_pdf_metadata(pdf_path: Path) -> int:
    """Rimuove metadati del motore di stampa e imposta solo i metadati della relazione."""
    reader = PdfReader(str(pdf_path))
    writer = PdfWriter()
    for page in reader.pages:
        writer.add_page(page)

    writer.add_metadata(
        {
            "/Title": "Identificazione di proteine atipiche nel dataset UCI Ecoli (Traccia A45)",
            "/Author": "Nicolò Amato, Flavio de Simone, Simone Fausto, Niccolò Tancredi",
            "/Subject": "Traccia A45: Curva errore/distanza e analisi di casi atipici su UCI Ecoli",
            "/Creator": "",
            "/Producer": "",
        }
    )

    tmp_out = pdf_path.with_suffix(".clean.pdf")
    with tmp_out.open("wb") as fh:
        writer.write(fh)
    tmp_out.replace(pdf_path)
    return len(reader.pages)


def build_pdf(project_dir: Path) -> tuple[Path, int]:
    results_dir = project_dir / "results"
    md_path = results_dir / "report.md"
    out_pdf = project_dir / "report.pdf"

    md_text = md_path.read_text(encoding="utf-8")
    html_str = preprocess_markdown_to_html(md_text, results_dir)
    browser = find_browser()

    with tempfile.TemporaryDirectory() as tmpdir:
        html_path = Path(tmpdir) / "report.html"
        html_path.write_text(html_str, encoding="utf-8")
        cmd = [
            browser,
            "--headless=new",
            "--disable-gpu",
            "--no-sandbox",
            "--no-pdf-header-footer",
            f"--print-to-pdf={out_pdf}",
            html_path.as_uri(),
        ]
        subprocess.run(cmd, check=True, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)

    n_pages = sanitize_pdf_metadata(out_pdf)
    return out_pdf, n_pages


if __name__ == "__main__":
    proj = Path(__file__).resolve().parent
    pdf_file, pages = build_pdf(proj)
    print(f"PDF generato: {pdf_file} ({pages} pagine)")
