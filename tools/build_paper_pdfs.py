"""Build publication-grade submission PDFs for all four VITA papers.

Converts:
  - docs/papers/PAPER_01_GROWING_NCA_FOUNDATIONS.md         -> docs/papers/pdf/VITA_Paper_01_Growing_NCA_Foundations.pdf
  - docs/papers/PAPER_02_VITA_CORE_V5_AND_ROBOTICS.md       -> docs/papers/pdf/VITA_Paper_02_VITA_Core_v5_and_Robotics.pdf
  - docs/papers/PAPER_03_WOLFRAM_AND_EFFECTIVE_PHYSICS.md   -> docs/papers/pdf/VITA_Paper_03_Wolfram_and_Effective_Physics.pdf
  - docs/papers/PAPER_04_VULKAN_RULIOLOGY_AND_3D_SPACETIME.md -> docs/papers/pdf/VITA_Paper_04_Vulkan_Ruliology_and_3D_Spacetime.pdf

Uses a math-safe Markdown-to-HTML academic preprint renderer, 100% offline inlined KaTeX v0.16.11
(with base64-embedded WOFF2 TeX math fonts), booktabs-style tables, auto-fit display equations,
numbered figures with crisp captions, and headless Chrome/Edge --print-to-pdf.
"""

from __future__ import annotations

import base64
import html
from pathlib import Path
import re
import subprocess
import tempfile

ROOT = Path(__file__).resolve().parents[1]
PAPERS_DIR = ROOT / "docs" / "papers"
PDF_DIR = PAPERS_DIR / "pdf"
KATEX_DIR = Path(__file__).resolve().parent / "_katex"

PAPER_SPECS = [
    ("PAPER_01_GROWING_NCA_FOUNDATIONS.md", "VITA_Paper_01_Growing_NCA_Foundations.pdf", "VITA Series — Paper 1 of 4: Growing NCA Foundations"),
    ("PAPER_02_VITA_CORE_V5_AND_ROBOTICS.md", "VITA_Paper_02_VITA_Core_v5_and_Robotics.pdf", "VITA Series — Paper 2 of 4: VITA Core (v1–v5) & Robotics"),
    ("PAPER_03_WOLFRAM_AND_EFFECTIVE_PHYSICS.md", "VITA_Paper_03_Wolfram_and_Effective_Physics.pdf", "VITA Series — Paper 3 of 4: Wolfram Open Problems & Real Physics"),
    ("PAPER_04_VULKAN_RULIOLOGY_AND_3D_SPACETIME.md", "VITA_Paper_04_Vulkan_Ruliology_and_3D_Spacetime.pdf", "VITA Series — Paper 4 of 4: Vulkan Ruliology & 3+1D Spacetime"),
]


def find_browser() -> Path:
    candidates = [
        Path(r"C:\Program Files\Google\Chrome\Application\chrome.exe"),
        Path(r"C:\Program Files (x86)\Google\Chrome\Application\chrome.exe"),
        Path(r"C:\Program Files\Microsoft\Edge\Application\msedge.exe"),
        Path(r"C:\Program Files\Microsoft\Edge\Application\msedge.exe"),
    ]
    for c in candidates:
        if c.exists():
            return c
    raise FileNotFoundError("Could not find Chrome or Edge for headless PDF rendering.")


def load_offline_katex_bundle() -> tuple[str, str, str]:
    """Load local KaTeX CSS (with WOFF2 fonts inlined as data URIs) + JS for 100% offline rendering."""
    css_path = KATEX_DIR / "katex.min.css"
    js_path = KATEX_DIR / "katex.min.js"
    ar_path = KATEX_DIR / "contrib" / "auto-render.min.js"
    if not (css_path.exists() and js_path.exists() and ar_path.exists()):
        raise FileNotFoundError(
            f"Offline KaTeX bundle missing in {KATEX_DIR}. Run: .venv\\Scripts\\python.exe tools\\fetch_katex.py"
        )

    css_text = css_path.read_text(encoding="utf-8")

    # Strip non-woff2 fallbacks (woff/ttf) and inline every WOFF2 font directly as base64 data URI
    def inline_woff2(m: re.Match) -> str:
        rel = m.group(1)
        fp = KATEX_DIR / rel
        if fp.exists():
            b64 = base64.b64encode(fp.read_bytes()).decode("ascii")
            return f"url(data:font/woff2;base64,{b64})"
        return m.group(0)

    css_text = re.sub(r"url\((fonts/[A-Za-z0-9_\-]+\.woff2)\)", inline_woff2, css_text)
    # Remove unreachable .woff and .ttf secondary src clauses so Chrome uses the embedded WOFF2 cleanly
    css_text = re.sub(r",url\(fonts/[A-Za-z0-9_\-]+\.(?:woff|ttf)\)format\([^)]+\)", "", css_text)

    js_text = js_path.read_text(encoding="utf-8")
    ar_text = ar_path.read_text(encoding="utf-8")
    return css_text, js_text, ar_text


def render_inline(text: str, base_dir: Path, in_table: bool = False, compact_table: bool = False) -> str:
    """Render inline Markdown while strictly protecting LaTeX math ($...$, $$...$$) and `code`."""
    tokens: list[str] = []

    def stash(html_frag: str) -> str:
        idx = len(tokens)
        tokens.append(html_frag)
        return f"\x00TOK{idx}\x00"

    # 1. Protect inline code spans first
    def repl_code(m: re.Match) -> str:
        code_txt = m.group(1)
        cls = ""
        if in_table and (not compact_table):
            if (len(code_txt) <= 18 and ("±" in code_txt or " / " in code_txt)) or (
                len(code_txt) <= 14 and re.fullmatch(r"[0-9,.\-+±×%<>/ ]+", code_txt)
            ):
                cls = ' class="nowrap-num"'
        return stash(f"<code{cls}>{html.escape(code_txt)}</code>")

    s = re.sub(r"`([^`]+)`", repl_code, text)

    # 2. Protect escaped \$ and \* before parsing math and emphasis
    s = s.replace(r"\$", "\x00DOLLAR\x00")
    s = s.replace(r"\*", "\x00STAR\x00")

    # 3. Protect display math $$...$$ and inline math $...$
    def repl_dmath(m: re.Match) -> str:
        return stash(f'<span class="math-display">$${html.escape(m.group(1).strip())}$$</span>')

    s = re.sub(r"\$\$(.+?)\$\$", repl_dmath, s)

    def repl_imath(m: re.Match) -> str:
        return stash(f'<span class="math-inline">${html.escape(m.group(1))}$</span>')

    s = re.sub(r"\$([^$\n]+?)\$", repl_imath, s)

    # 4. Protect Markdown links [label](href)
    def repl_link(m: re.Match) -> str:
        lbl_raw, href = m.group(1), m.group(2).strip()
        lbl_html = render_inline(lbl_raw, base_dir, in_table=in_table, compact_table=compact_table)
        if href.startswith(("http://", "https://", "mailto:")):
            return stash(f'<a href="{html.escape(href)}">{lbl_html}</a>')
        return stash(f'<span class="local-ref">{lbl_html}</span>')

    s = re.sub(r"\[([^\]]+)\]\(([^)]+)\)", repl_link, s)

    # 5. Escape remaining HTML entities safely
    s = html.escape(s)

    # 6. Bold+italic, bold, italic (safe because math, code & escaped \* are stashed!)
    s = re.sub(r"\*\*\*(.+?)\*\*\*", r"<strong><em>\1</em></strong>", s)
    s = re.sub(r"\*\*(.+?)\*\*", r"<strong>\1</strong>", s)
    s = re.sub(r"(?<!\w)\*([^*\n]+?)\*(?!\w)", r"<em>\1</em>", s)

    # 7. Restore escaped characters and stashed tokens
    s = s.replace("\x00DOLLAR\x00", "$")
    s = s.replace("\x00STAR\x00", "*")
    for idx in range(len(tokens) - 1, -1, -1):
        s = s.replace(f"\x00TOK{idx}\x00", tokens[idx])
    return s


def embed_image_data_uri(img_path: Path) -> str:
    data = img_path.read_bytes()
    ext = img_path.suffix.lower().lstrip(".")
    mime = "image/png" if ext == "png" else ("image/jpeg" if ext in ("jpg", "jpeg") else f"image/{ext}")
    b64 = base64.b64encode(data).decode("ascii")
    return f"data:{mime};base64,{b64}"


def parse_table_row(line: str) -> list[str]:
    """Split a Markdown table row on | while respecting `code` and $math$ spans."""
    s = line.strip()
    if s.startswith("|"):
        s = s[1:]
    if s.endswith("|"):
        s = s[:-1]

    cells: list[str] = []
    buf: list[str] = []
    in_code = False
    in_math = False
    i = 0
    n = len(s)
    while i < n:
        ch = s[i]
        if ch == "`" and not in_math:
            in_code = not in_code
            buf.append(ch)
            i += 1
        elif ch == "$" and not in_code and (i == 0 or s[i - 1] != "\\"):
            in_math = not in_math
            buf.append(ch)
            i += 1
        elif ch == "\\" and i + 1 < n and s[i + 1] == "|" and not in_math:
            # Escaped pipe outside math -> literal |
            buf.append("|")
            i += 2
        elif ch == "|" and not in_code and not in_math:
            cells.append("".join(buf).strip())
            buf = []
            i += 1
        else:
            buf.append(ch)
            i += 1
    cells.append("".join(buf).strip())
    return cells


def is_code_heavy_text(text: str) -> bool:
    if text.startswith("**Primary ") or text.startswith("Primary "):
        return True
    codes = [m.group(1) for m in re.finditer(r"`([^`]+)`", text)]
    if any(len(c) >= 28 and " " not in c for c in codes):
        return True
    return sum(1 for c in codes if len(c) >= 16) >= 3


def markdown_to_academic_html(
    md_path: Path,
    running_header: str,
    katex_css: str,
    katex_js: str,
    katex_ar_js: str,
) -> str:
    raw = md_path.read_text(encoding="utf-8")
    lines = raw.splitlines()
    base_dir = md_path.parent

    title = ""
    meta_lines: list[str] = []
    body_start = 0

    # Extract H1 title and immediate metadata block before first '---'
    i = 0
    while i < len(lines):
        ln = lines[i].strip()
        if ln.startswith("# "):
            title = ln[2:].strip()
            i += 1
            break
        i += 1

    while i < len(lines):
        ln = lines[i].strip()
        if ln == "---":
            body_start = i + 1
            break
        if ln:
            meta_lines.append(ln)
        i += 1

    body_lines = lines[body_start:]
    out: list[str] = []
    fig_counter = 0
    in_abstract = False
    abstract_buf: list[str] = []

    def flush_abstract() -> None:
        nonlocal in_abstract, abstract_buf
        if in_abstract:
            out.append('<section class="abstract-box"><h2>Abstract</h2>' + "\n".join(abstract_buf) + "</section>")
            in_abstract = False
            abstract_buf = []

    def emit(fragment: str) -> None:
        if in_abstract:
            abstract_buf.append(fragment)
        else:
            out.append(fragment)

    idx = 0
    n = len(body_lines)
    while idx < n:
        line = body_lines[idx]
        s = line.strip()

        if not s:
            idx += 1
            continue

        # Horizontal rule
        if s == "---":
            if in_abstract:
                flush_abstract()
            else:
                emit('<hr class="sec-rule" />')
            idx += 1
            continue

        # Fenced code block
        if s.startswith("```"):
            lang = s[3:].strip()
            code_lines = []
            idx += 1
            while idx < n and not body_lines[idx].strip().startswith("```"):
                code_lines.append(body_lines[idx])
                idx += 1
            idx += 1
            code_html = html.escape("\n".join(code_lines))
            emit(f'<pre class="code-block"><code class="lang-{html.escape(lang)}">{code_html}</code></pre>')
            continue

        # Standalone display math $$ ... $$
        if s.startswith("$$") and s.endswith("$$") and len(s) > 4:
            expr = html.escape(s[2:-2].strip())
            emit(f'<div class="math-block">$${expr}$$</div>')
            idx += 1
            continue
        if s.startswith("$$"):
            math_lines = [s[2:]]
            idx += 1
            while idx < n and not body_lines[idx].strip().endswith("$$"):
                math_lines.append(body_lines[idx])
                idx += 1
            if idx < n:
                math_lines.append(body_lines[idx].strip()[:-2])
                idx += 1
            expr = html.escape("\n".join(math_lines).strip())
            emit(f'<div class="math-block">$${expr}$$</div>')
            continue

        # Headings
        hm = re.match(r"^(#{2,4})\s+(.+)$", s)
        if hm:
            level = len(hm.group(1))
            htxt = hm.group(2).strip()
            if level == 2 and htxt.lower() == "abstract":
                in_abstract = True
                abstract_buf = []
                idx += 1
                continue
            if in_abstract:
                flush_abstract()
            cls = ' class="references-heading"' if htxt.lower() == "references" else ""
            emit(f"<h{level}{cls}>{render_inline(htxt, base_dir)}</h{level}>")
            idx += 1
            continue

        # Standalone image ![caption](path)
        im = re.match(r"^!\[([^\]]*)\]\(([^)]+)\)$", s)
        if im:
            cap_raw, href = im.group(1).strip(), im.group(2).strip()
            img_file = (base_dir / href).resolve()
            if img_file.exists():
                fig_counter += 1
                uri = embed_image_data_uri(img_file)
                emit(
                    f'<figure class="paper-figure">'
                    f'<img src="{uri}" alt="{html.escape(cap_raw)}" />'
                    f'<figcaption><strong>Figure {fig_counter}.</strong> {render_inline(cap_raw, base_dir)}</figcaption>'
                    f"</figure>"
                )
            idx += 1
            continue

        # Markdown Table
        if s.startswith("|") and idx + 1 < n and re.match(r"^\|[\s:\-|]+\|$", body_lines[idx + 1].strip()):
            headers = parse_table_row(body_lines[idx])
            align_spec = parse_table_row(body_lines[idx + 1])
            aligns = []
            for a in align_spec:
                if a.startswith(":") and a.endswith(":"):
                    aligns.append("center")
                elif a.endswith(":"):
                    aligns.append("right")
                else:
                    aligns.append("left")
            idx += 2
            rows = []
            while idx < n and body_lines[idx].strip().startswith("|"):
                rows.append(parse_table_row(body_lines[idx]))
                idx += 1
            n_cols = len(headers)
            is_compact = n_cols >= 8
            tbl_cls = "paper-table compact-table" if is_compact else "paper-table"
            th_html = "".join(
                f'<th style="text-align:{aligns[c] if c < len(aligns) else "left"}">'
                f"{render_inline(h, base_dir, in_table=True, compact_table=is_compact)}</th>"
                for c, h in enumerate(headers)
            )
            tr_html_list = []
            for r in rows:
                tds = "".join(
                    f'<td style="text-align:{aligns[c] if c < len(aligns) else "left"}">'
                    f"{render_inline(r[c] if c < len(r) else '', base_dir, in_table=True, compact_table=is_compact)}</td>"
                    for c in range(n_cols)
                )
                tr_html_list.append(f"<tr>{tds}</tr>")
            emit(
                f'<div class="table-wrap"><table class="{tbl_cls}">'
                f"<thead><tr>{th_html}</tr></thead>"
                f"<tbody>{''.join(tr_html_list)}</tbody>"
                f"</table></div>"
            )
            continue

        # Ordered or unordered lists (supporting nested bullets and multi-line indented items)
        if re.match(r"^(\d+\.\s+|-\s+)", s):
            is_ol = bool(re.match(r"^\d+\.\s+", s))
            tag = "ol" if is_ol else "ul"
            items: list[str] = []
            while idx < n:
                cur = body_lines[idx]
                cs = cur.strip()
                if not cs:
                    idx += 1
                    break
                if cs == "---" or cs.startswith("#") or cs.startswith("```") or cs.startswith("|") or cs.startswith("!["):
                    break
                if (cur.startswith("  ") or cur.startswith("\t")) and cs.startswith("- "):
                    sub_items = []
                    while idx < n and (body_lines[idx].startswith("  ") or body_lines[idx].startswith("\t")) and body_lines[idx].strip().startswith("- "):
                        sub_items.append(f"<li>{render_inline(body_lines[idx].strip()[2:].strip(), base_dir)}</li>")
                        idx += 1
                    if items:
                        items[-1] = items[-1][:-5] + f"<ul>{''.join(sub_items)}</ul></li>"
                    continue
                if is_ol and re.match(r"^\d+\.\s+", cs):
                    item_txt = re.sub(r"^\d+\.\s+", "", cs)
                    idx += 1
                    while idx < n and (body_lines[idx].startswith("   ") or body_lines[idx].startswith("\t")) and not body_lines[idx].strip().startswith("- "):
                        item_txt += " " + body_lines[idx].strip()
                        idx += 1
                    li_cls = ' class="left-align"' if is_code_heavy_text(item_txt) else ""
                    items.append(f"<li{li_cls}>{render_inline(item_txt, base_dir)}</li>")
                elif (not is_ol) and cs.startswith("- "):
                    item_txt = cs[2:].strip()
                    idx += 1
                    while idx < n and body_lines[idx].startswith("  ") and not body_lines[idx].strip().startswith("- "):
                        item_txt += " " + body_lines[idx].strip()
                        idx += 1
                    li_cls = ' class="left-align"' if is_code_heavy_text(item_txt) else ""
                    items.append(f"<li{li_cls}>{render_inline(item_txt, base_dir)}</li>")
                else:
                    break
            emit(f"<{tag}>{''.join(items)}</{tag}>")
            continue

        # Standard paragraph (merge consecutive plain lines)
        para_lines = [s]
        idx += 1
        while idx < n:
            nxt = body_lines[idx].strip()
            if (
                not nxt
                or nxt == "---"
                or nxt.startswith(("#", "```", "|", "![", "$$", "- "))
                or re.match(r"^\d+\.\s+", nxt)
            ):
                break
            para_lines.append(nxt)
            idx += 1
        para_raw = " ".join(para_lines)
        # Look ahead past blank lines to keep short intro lines glued to an immediately following code block
        look = idx
        while look < n and not body_lines[look].strip():
            look += 1
        precedes_code = look < n and body_lines[look].strip().startswith("```")
        classes = []
        if is_code_heavy_text(para_raw):
            classes.append("left-align")
        if precedes_code:
            classes.append("code-intro")
        p_cls = f' class="{" ".join(classes)}"' if classes else ""
        emit(f"<p{p_cls}>{render_inline(para_raw, base_dir)}</p>")

    if in_abstract:
        flush_abstract()

    # Render title block metadata cleanly
    meta_html_parts = []
    for ml in meta_lines:
        if ml.startswith("**Author:**"):
            meta_html_parts.append(f'<div class="paper-author">{render_inline(ml.replace("**Author:**", "").strip(), base_dir)}</div>')
        elif ml.startswith("**Code & Reproducibility:**"):
            meta_html_parts.append(f'<div class="paper-repo">{render_inline(ml, base_dir)}</div>')
        elif ml.startswith("**Series Position:**"):
            meta_html_parts.append(f'<div class="paper-series">{render_inline(ml.replace("**Series Position:**", "").strip(), base_dir)}</div>')
        else:
            meta_html_parts.append(f'<div class="paper-meta-line">{render_inline(ml, base_dir)}</div>')

    meta_block = "\n".join(meta_html_parts)
    body_html = "\n".join(out)
    css_running_header = running_header.replace("\\", "\\\\").replace('"', '\\"')

    return f"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="utf-8" />
<title>{html.escape(title)}</title>
<style>
{katex_css}
</style>
<style>
  @page {{
    size: A4;
    margin: 18mm 16mm 19mm 16mm;
    @top-left {{
      content: "{css_running_header}";
      font-family: Georgia, "Times New Roman", serif;
      font-size: 7.5pt;
      color: #64748b;
    }}
    @top-right {{
      content: "Francis Renzaho (2026)";
      font-family: Georgia, "Times New Roman", serif;
      font-size: 7.5pt;
      color: #64748b;
    }}
    @bottom-center {{
      content: counter(page) " / " counter(pages);
      font-family: Georgia, "Times New Roman", serif;
      font-size: 8pt;
      color: #475569;
    }}
  }}
  @page :first {{
    @top-left {{ content: none; }}
    @top-right {{ content: none; }}
  }}

  * {{ box-sizing: border-box; }}
  body {{
    font-family: Georgia, "Times New Roman", Cambria, serif;
    font-size: 9.6pt;
    line-height: 1.46;
    color: #0f172a;
    margin: 0;
    padding: 0;
    background: #ffffff;
  }}

  header.title-block {{
    text-align: center;
    margin-bottom: 13pt;
    padding-bottom: 9pt;
    border-bottom: 1.5pt solid #0f172a;
  }}
  header.title-block h1 {{
    font-size: 16.2pt;
    line-height: 1.24;
    font-weight: 700;
    color: #0b101b;
    margin: 0 0 8pt 0;
  }}
  .paper-series {{
    font-family: "Segoe UI", Arial, sans-serif;
    font-size: 8.3pt;
    font-weight: 600;
    letter-spacing: 0.03em;
    text-transform: uppercase;
    color: #1d4ed8;
    margin-bottom: 5pt;
  }}
  .paper-author {{
    font-size: 11pt;
    font-weight: 600;
    color: #1e293b;
    margin-bottom: 3pt;
  }}
  .paper-repo {{
    font-family: "Segoe UI", Arial, sans-serif;
    font-size: 8.4pt;
    color: #334155;
    margin-bottom: 6pt;
  }}
  .paper-meta-line {{
    font-size: 8.2pt;
    line-height: 1.38;
    color: #334155;
    text-align: left;
    margin: 2.5pt 0;
  }}

  section.abstract-box {{
    background: #f8fafc;
    border-left: 2.8pt solid #1e3a8a;
    border-top: 0.5pt solid #cbd5e1;
    border-right: 0.5pt solid #cbd5e1;
    border-bottom: 0.5pt solid #cbd5e1;
    padding: 9pt 12pt 8pt 12pt;
    margin: 0 0 13pt 0;
    font-size: 9.0pt;
    line-height: 1.43;
  }}
  section.abstract-box h2 {{
    font-size: 10.3pt;
    text-transform: uppercase;
    letter-spacing: 0.06em;
    margin: 0 0 5pt 0;
    border: none;
    padding: 0;
    color: #1e3a8a;
  }}
  section.abstract-box p, section.abstract-box li {{
    text-align: justify;
  }}

  h2 {{
    font-size: 12.0pt;
    font-weight: 700;
    color: #0f172a;
    margin: 14pt 0 6pt 0;
    padding-bottom: 2.5pt;
    border-bottom: 0.8pt solid #94a3b8;
    break-after: avoid;
    page-break-after: avoid;
  }}
  h3 {{
    font-size: 10.4pt;
    font-weight: 700;
    color: #1e293b;
    margin: 10.5pt 0 4pt 0;
    break-after: avoid;
    page-break-after: avoid;
  }}
  h4 {{
    font-size: 9.7pt;
    font-weight: 700;
    color: #1e3a8a;
    margin: 8.5pt 0 3pt 0;
    break-after: avoid;
    page-break-after: avoid;
  }}

  p {{
    margin: 0 0 6.5pt 0;
    text-align: justify;
    hyphens: auto;
  }}
  p.left-align, li.left-align {{
    text-align: left;
    hyphens: none;
  }}
  p.code-intro {{
    break-after: avoid;
    page-break-after: avoid;
  }}
  ul, ol {{
    margin: 3pt 0 7pt 0;
    padding-left: 16pt;
  }}
  li {{
    margin-bottom: 3.2pt;
    text-align: justify;
  }}
  li > ul {{
    margin: 2pt 0 2pt 0;
  }}

  hr.sec-rule {{
    border: none;
    border-top: 0.5pt solid #e2e8f0;
    margin: 9pt 0;
  }}

  code {{
    font-family: Consolas, "Cascadia Mono", "Courier New", monospace;
    font-size: 8.2pt;
    background: #f1f5f9;
    padding: 0.4pt 2.2pt;
    border-radius: 2pt;
    color: #0f172a;
  }}
  code.nowrap-num {{
    white-space: nowrap;
  }}
  pre.code-block {{
    background: #f8fafc;
    border: 0.6pt solid #cbd5e1;
    border-left: 2.5pt solid #475569;
    padding: 7pt 9pt;
    margin: 7pt 0 9pt 0;
    font-size: 7.6pt;
    line-height: 1.35;
    white-space: pre-wrap;
    word-break: break-word;
    break-inside: avoid;
    page-break-inside: avoid;
  }}
  pre.code-block code {{
    background: transparent;
    padding: 0;
    font-size: 7.6pt;
  }}

  .math-block, .math-display {{
    display: block;
    text-align: center;
    margin: 6pt 0 7pt 0;
    width: 100%;
    break-inside: avoid;
    page-break-inside: avoid;
  }}
  .katex {{ font-size: 1.0em; }}
  .katex-display {{ margin: 3pt 0 !important; overflow: visible !important; }}

  .table-wrap {{
    margin: 8pt 0 11pt 0;
    width: 100%;
  }}
  table.paper-table {{
    width: 100%;
    border-collapse: collapse;
    font-family: "Segoe UI", Arial, sans-serif;
    font-size: 7.5pt;
    line-height: 1.32;
    border-top: 1.3pt solid #0f172a;
    border-bottom: 1.3pt solid #0f172a;
  }}
  table.paper-table.compact-table {{
    font-size: 6.5pt;
    line-height: 1.24;
  }}
  table.paper-table thead {{
    display: table-header-group;
  }}
  table.paper-table tr {{
    break-inside: avoid;
    page-break-inside: avoid;
  }}
  table.paper-table th {{
    background: #f1f5f9;
    color: #0f172a;
    font-weight: 700;
    padding: 4pt 3.5pt;
    border-bottom: 0.9pt solid #475569;
    vertical-align: bottom;
  }}
  table.paper-table td {{
    padding: 3pt 3.5pt;
    border-bottom: 0.4pt solid #e2e8f0;
    vertical-align: top;
    word-break: break-word;
  }}
  table.paper-table tbody tr:nth-child(even) {{
    background: #fafbfc;
  }}
  table.paper-table code {{
    font-size: 0.92em;
    background: transparent;
    padding: 0;
  }}
  table.paper-table .katex {{
    font-size: 0.98em;
  }}

  figure.paper-figure {{
    margin: 8.5pt 0 10.5pt 0;
    padding: 5pt;
    border: 0.5pt solid #cbd5e1;
    background: #ffffff;
    text-align: center;
    break-inside: avoid;
    page-break-inside: avoid;
  }}
  figure.paper-figure img {{
    max-width: 100%;
    max-height: 132mm;
    width: auto;
    height: auto;
    display: block;
    margin: 0 auto 4.5pt auto;
    border-radius: 2pt;
  }}
  figure.paper-figure figcaption {{
    font-family: "Segoe UI", Arial, sans-serif;
    font-size: 8.0pt;
    line-height: 1.35;
    color: #334155;
    text-align: left;
    padding: 0 3pt;
  }}

  a {{ color: #1d4ed8; text-decoration: none; }}
  .local-ref {{ color: #1e293b; }}

  .references-heading + ol {{
    font-size: 8.4pt;
    line-height: 1.35;
  }}
  .references-heading + ol li {{
    text-align: left;
    margin-bottom: 2.2pt;
  }}
</style>
</head>
<body>
  <header class="title-block">
    <h1>{render_inline(title, base_dir)}</h1>
    {meta_block}
  </header>
  <main>
    {body_html}
  </main>
<script>
{katex_js}
</script>
<script>
{katex_ar_js}
</script>
<script>
  (function() {{
    renderMathInElement(document.body, {{
      delimiters: [
        {{left: "$$", right: "$$", display: true}},
        {{left: "$", right: "$", display: false}}
      ],
      throwOnError: false,
      strict: false
    }});
    // Auto-scale any unusually wide display equations so they never clip A4 margins
    document.querySelectorAll(".katex-display").forEach(function(disp) {{
      var inner = disp.querySelector(".katex");
      if (!inner) return;
      var avail = disp.clientWidth;
      var needed = inner.scrollWidth;
      if (avail > 0 && needed > avail) {{
        var ratio = Math.max(0.68, (avail / needed) * 0.98);
        inner.style.fontSize = (ratio * 100).toFixed(1) + "%";
      }}
    }});
  }})();
</script>
</body>
</html>
"""


def render_pdf(browser: Path, html_path: Path, pdf_path: Path) -> None:
    pdf_path.parent.mkdir(parents=True, exist_ok=True)
    cmd = [
        str(browser),
        "--headless=new",
        "--disable-gpu",
        "--no-sandbox",
        "--allow-file-access-from-files",
        "--virtual-time-budget=8000",
        "--no-pdf-header-footer",
        f"--print-to-pdf={pdf_path}",
        html_path.resolve().as_uri(),
    ]
    res = subprocess.run(cmd, capture_output=True, text=True, timeout=60)
    if res.returncode != 0 or not pdf_path.exists():
        raise RuntimeError(f"Browser PDF render failed ({res.returncode}):\n{res.stderr}")


def main() -> None:
    browser = find_browser()
    katex_css, katex_js, katex_ar_js = load_offline_katex_bundle()
    print(f"Using browser: {browser}")
    print(f"Loaded offline KaTeX bundle ({len(katex_css) // 1024} KB inlined CSS+fonts)")
    PDF_DIR.mkdir(parents=True, exist_ok=True)

    with tempfile.TemporaryDirectory(prefix="vita_pdfs_") as tmp:
        tmp_dir = Path(tmp)
        for md_name, pdf_name, header in PAPER_SPECS:
            md_path = PAPERS_DIR / md_name
            pdf_path = PDF_DIR / pdf_name
            html_str = markdown_to_academic_html(md_path, header, katex_css, katex_js, katex_ar_js)
            html_path = tmp_dir / md_name.replace(".md", ".html")
            html_path.write_text(html_str, encoding="utf-8")
            render_pdf(browser, html_path, pdf_path)
            size_mb = pdf_path.stat().st_size / (1024 * 1024)
            print(f"[OK] {pdf_path.relative_to(ROOT)} ({size_mb:.2f} MB)")


if __name__ == "__main__":
    main()
