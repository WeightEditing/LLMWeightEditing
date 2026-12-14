"""Use the conference template for REPORT.md and Chrome for other Markdown files."""
from __future__ import annotations

import argparse
import html
from pathlib import Path
import re
import subprocess
import tempfile

ROOT = Path(__file__).resolve().parents[1]
SRC_MD = ROOT / "REPORT.md"
OUT_PDF = ROOT / "pdf" / "REPORT.pdf"
REPO_BLOB = "https://github.com/WeightEditing/LLMWeightEditing/blob/main/"
CHROME = Path("/Applications/Google Chrome.app/Contents/MacOS/Google Chrome")


def format_inline(text: str) -> str:
    """Convert inline markdown (**bold**, *italic*, `code`, links, autolinks, escaped $/\\*/\\|) to HTML."""
    text = text.replace("\\$", "$").replace("\\|", "|")

    # Protect inline code spans first
    code_tokens: list[str] = []

    def _stash_code(m: re.Match[str]) -> str:
        idx = len(code_tokens)
        code_tokens.append(f"<code>{html.escape(m.group(1))}</code>")
        return f"\x00CODE{idx}\x00"

    text = re.sub(r"`([^`]+)`", _stash_code, text)

    # Protect explicit links [label](href) and autolinks <https://...>
    link_tokens: list[str] = []

    def _stash_link(m: re.Match[str]) -> str:
        idx = len(link_tokens)
        label = format_inline_no_code(m.group(1))
        target = m.group(2)
        if not re.match(r"^(https?:|mailto:|#)", target):
            target = REPO_BLOB + target.removeprefix("./")
        href = html.escape(target, quote=True)
        link_tokens.append(f'<a href="{href}">{label}</a>')
        return f"\x00LINK{idx}\x00"

    def _stash_autolink(m: re.Match[str]) -> str:
        idx = len(link_tokens)
        url = m.group(1)
        href = html.escape(url, quote=True)
        link_tokens.append(f'<a href="{href}">{html.escape(url)}</a>')
        return f"\x00LINK{idx}\x00"

    text = re.sub(r"\[([^\]]+)\]\(([^)]+)\)", _stash_link, text)
    text = re.sub(r"<(https?://[^>]+)>", _stash_autolink, text)

    text = format_inline_no_code(text)

    for idx, tok in enumerate(link_tokens):
        text = text.replace(f"\x00LINK{idx}\x00", tok)
    for idx, tok in enumerate(code_tokens):
        text = text.replace(f"\x00CODE{idx}\x00", tok)
    return text


def format_inline_no_code(text: str) -> str:
    text = text.replace("\\*", "\x00AST\x00")
    text = html.escape(text)
    text = re.sub(r"\*\*([^*]+)\*\*", r"<strong>\1</strong>", text)
    text = re.sub(r"\*([^*]+)\*", r"<em>\1</em>", text)
    return text.replace("\x00AST\x00", "*")


def is_table_sep(line: str) -> bool:
    s = line.strip()
    if not (s.startswith("|") and s.endswith("|")):
        return False
    cells = [c.strip() for c in s.strip("|").split("|")]
    return all(bool(re.fullmatch(r":?-{3,}:?", c)) for c in cells)


def split_table_row(line: str) -> list[str]:
    return [c.strip() for c in re.split(r"(?<!\\)\|", line.strip().strip("|"))]


def md_to_html(md_text: str) -> str:
    lines = md_text.splitlines()
    out: list[str] = []
    i = 0
    n = len(lines)

    while i < n:
        line = lines[i]
        stripped = line.strip()

        if not stripped:
            i += 1
            continue

        if stripped == "---":
            out.append("<hr>")
            i += 1
            continue

        # Fenced code block
        if stripped.startswith("```"):
            i += 1
            code_lines: list[str] = []
            while i < n and not lines[i].strip().startswith("```"):
                code_lines.append(lines[i])
                i += 1
            if i < n and lines[i].strip().startswith("```"):
                i += 1
            out.append(f"<pre><code>{html.escape(chr(10).join(code_lines))}</code></pre>")
            continue

        # Headings
        hm = re.match(r"^(#{1,6})\s+(.*)$", stripped)
        if hm:
            lvl = len(hm.group(1))
            out.append(f"<h{lvl}>{format_inline(hm.group(2))}</h{lvl}>")
            i += 1
            continue

        # Consecutive image lines -> figure(s), merging trailing *Figure N: ...* caption if present
        if re.match(r"^!\[[^\]]*\]\([^)]+\)$", stripped):
            imgs: list[tuple[str, str]] = []
            while i < n and re.match(r"^!\[([^\]]*)\]\(([^)]+)\)$", lines[i].strip()):
                im = re.match(r"^!\[([^\]]*)\]\(([^)]+)\)$", lines[i].strip())
                assert im is not None
                alt, rel = im.group(1), im.group(2)
                abs_src = (ROOT / rel).resolve().as_uri()
                imgs.append((alt, abs_src))
                i += 1
            explicit_cap: str | None = None
            j = i
            while j < n and not lines[j].strip():
                j += 1
            if j < n and lines[j].strip().startswith("*Figure ") and lines[j].strip().endswith("*"):
                explicit_cap = format_inline(lines[j].strip()[1:-1])
                i = j + 1
            for k_img, (alt, src) in enumerate(imgs):
                cap_html = (
                    explicit_cap
                    if (explicit_cap is not None and k_img == len(imgs) - 1)
                    else html.escape(alt)
                )
                out.append(
                    f'<figure><img src="{src}" alt="{html.escape(alt)}">'
                    f"<figcaption>{cap_html}</figcaption></figure>"
                )
            continue

        # Markdown table
        if stripped.startswith("|") and i + 1 < n and is_table_sep(lines[i + 1]):
            headers = split_table_row(stripped)
            i += 2
            rows: list[list[str]] = []
            while i < n and lines[i].strip().startswith("|"):
                rows.append(split_table_row(lines[i]))
                i += 1
            wide_cls = ' class="wide-table"' if len(headers) >= 8 else ""
            tbl = [f'<div class="table-wrap"><table{wide_cls}><thead><tr>']
            for h in headers:
                tbl.append(f"<th>{format_inline(h)}</th>")
            tbl.append("</tr></thead><tbody>")
            for row in rows:
                tbl.append("<tr>")
                for c in row:
                    tbl.append(f"<td>{format_inline(c)}</td>")
                tbl.append("</tr>")
            tbl.append("</tbody></table></div>")
            out.append("".join(tbl))
            continue

        # Unordered list (supporting indented ordered sub-items)
        if re.match(r"^-\s+", stripped):
            items: list[str] = []
            while i < n and re.match(r"^-\s+(.*)$", lines[i]):
                m = re.match(r"^-\s+(.*)$", lines[i])
                assert m is not None
                li_body = format_inline(m.group(1))
                i += 1
                sub_items: list[str] = []
                while i < n and re.match(r"^\s{2,}\d+\.\s+(.*)$", lines[i]):
                    sm = re.match(r"^\s{2,}\d+\.\s+(.*)$", lines[i])
                    assert sm is not None
                    sub_items.append(f"<li>{format_inline(sm.group(1))}</li>")
                    i += 1
                if sub_items:
                    li_body += "<ol>" + "".join(sub_items) + "</ol>"
                items.append(f"<li>{li_body}</li>")
            out.append("<ul>" + "".join(items) + "</ul>")
            continue

        # Ordered list
        if re.match(r"^\d+\.\s+", stripped):
            items = []
            while i < n and re.match(r"^\d+\.\s+(.*)$", lines[i].strip()):
                m = re.match(r"^\d+\.\s+(.*)$", lines[i].strip())
                assert m is not None
                items.append(f"<li>{format_inline(m.group(1))}</li>")
                i += 1
            out.append("<ol>" + "".join(items) + "</ol>")
            continue

        # Table caption italic paragraph (*Table N: ...*)
        if stripped.startswith("*Table ") and stripped.endswith("*"):
            out.append(f'<p class="table-caption">{format_inline(stripped)}</p>')
            i += 1
            continue

        # Regular paragraph
        para_lines = [stripped]
        i += 1
        while (
            i < n
            and lines[i].strip()
            and not lines[i].strip().startswith(("#", "---", "|", "- ", "![", "```"))
            and not re.match(r"^\d+\.\s+", lines[i].strip())
        ):
            para_lines.append(lines[i].strip())
            i += 1
        out.append(f"<p>{format_inline(' '.join(para_lines))}</p>")

    return "\n".join(out)


def build_html_doc(body_html: str, src_label: str = "REPORT.md") -> str:
    return f"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="utf-8">
<title>Combining LLM Weight Editing with Gradient Training</title>
<style>
  @page {{
    size: letter;
    margin: 0.52in 0.55in 0.55in 0.55in;
  }}
  * {{
    box-sizing: border-box;
  }}
  body {{
    font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", Helvetica, Arial, sans-serif;
    font-size: 9.2pt;
    line-height: 1.42;
    color: #1a1a1a;
    margin: 0;
    padding: 0;
  }}
  .top-meta {{
    font-size: 7.8pt;
    color: #666666;
    margin-bottom: 6pt;
  }}
  h1 {{
    font-size: 16.5pt;
    line-height: 1.2;
    margin: 0 0 8pt 0;
    color: #111111;
    border-bottom: 1.5pt solid #d0d7de;
    padding-bottom: 5pt;
  }}
  h2 {{
    font-size: 12.2pt;
    margin: 13pt 0 5pt 0;
    color: #111111;
    border-bottom: 0.75pt solid #e5e7eb;
    padding-bottom: 2.5pt;
    break-after: avoid;
  }}
  h3 {{
    font-size: 10.3pt;
    margin: 10pt 0 4pt 0;
    color: #1f2937;
    break-after: avoid;
  }}
  p {{
    margin: 0 0 6pt 0;
    text-align: left;
  }}
  ul, ol {{
    margin: 3pt 0 7pt 0;
    padding-left: 16pt;
  }}
  li {{
    margin-bottom: 3.5pt;
  }}
  hr {{
    border: none;
    border-top: 0.75pt solid #e5e7eb;
    margin: 10pt 0;
  }}
  code {{
    font-family: ui-monospace, SFMono-Regular, Menlo, Monaco, Consolas, monospace;
    font-size: 8.3pt;
    background: #f3f4f6;
    padding: 0.8pt 2.6pt;
    border-radius: 2.5pt;
    color: #1f2937;
  }}
  pre {{
    margin: 6pt 0 8pt 0;
    padding: 7pt 9pt;
    background: #f8fafc;
    border: 0.6pt solid #d0d7de;
    border-radius: 4pt;
    font-family: ui-monospace, SFMono-Regular, Menlo, Monaco, Consolas, monospace;
    font-size: 7.8pt;
    line-height: 1.35;
    white-space: pre-wrap;
    break-inside: avoid;
  }}
  pre code {{
    background: none;
    padding: 0;
    font-size: inherit;
  }}
  a {{
    color: #1d4ed8;
    text-decoration: none;
  }}
  figure {{
    margin: 7pt auto 8pt auto;
    padding: 4pt;
    border: 0.6pt solid #e2e8f0;
    border-radius: 4pt;
    background: #ffffff;
    text-align: center;
    break-inside: avoid;
  }}
  figure img {{
    display: block;
    max-width: 100%;
    max-height: 3.30in;
    width: auto;
    height: auto;
    margin: 0 auto;
  }}
  figcaption {{
    font-size: 7.7pt;
    color: #555555;
    margin-top: 3pt;
  }}
  .table-wrap {{
    margin: 6pt 0 4pt 0;
    break-inside: avoid;
  }}
  table {{
    width: 100%;
    border-collapse: collapse;
    font-size: 7.4pt;
    line-height: 1.26;
  }}
  table.wide-table {{
    font-size: 6.45pt;
    line-height: 1.22;
  }}
  table.wide-table th, table.wide-table td {{
    padding: 2.4pt 2.8pt;
  }}
  table code {{
    font-size: inherit;
    padding: 0.4pt 1.8pt;
  }}
  th, td {{
    border: 0.5pt solid #d0d7de;
    padding: 3.5pt 4.5pt;
    text-align: left;
    vertical-align: top;
  }}
  thead th {{
    background: #f6f8fa;
    font-weight: 600;
    color: #111827;
  }}
  tbody tr:nth-child(even) {{
    background: #fafbfc;
  }}
  .table-caption {{
    font-size: 7.8pt;
    color: #555555;
    margin: 2pt 0 8pt 0;
  }}
</style>
</head>
<body>
<div class="top-meta">Source: {html.escape(src_label)} · Repo: WeightEditing/LLMWeightEditing</div>
{body_html}
</body>
</html>
"""


def export_pdf(src_md: Path, out_pdf: Path) -> None:
    if src_md.resolve() == SRC_MD:
        if __package__:
            from .build_report import build
        else:
            from build_report import build
        build(src_md, out_pdf)
        return
    assert CHROME.exists(), f"Chrome binary not found at {CHROME}"
    out_pdf.parent.mkdir(parents=True, exist_ok=True)
    md_text = src_md.read_text(encoding="utf-8")
    body = md_to_html(md_text)
    try:
        src_label = str(src_md.relative_to(ROOT))
    except ValueError:
        src_label = src_md.name
    full_html = build_html_doc(body, src_label=src_label)

    with tempfile.NamedTemporaryFile("w", suffix=".html", delete=False, encoding="utf-8") as tmp:
        tmp.write(full_html)
        tmp_path = Path(tmp.name)

    try:
        cmd = [
            str(CHROME),
            "--headless=new",
            "--disable-gpu",
            "--no-pdf-header-footer",
            f"--print-to-pdf={out_pdf}",
            tmp_path.as_uri(),
        ]
        subprocess.run(cmd, check=True)
    finally:
        tmp_path.unlink(missing_ok=True)

    assert out_pdf.exists() and out_pdf.stat().st_size > 0
    print(f"Wrote {out_pdf.relative_to(ROOT)} ({out_pdf.stat().st_size:,} bytes)")


def main() -> None:
    p = argparse.ArgumentParser(description="Export markdown report to print-ready PDF.")
    p.add_argument("--src", type=Path, default=SRC_MD, help="Input markdown path")
    p.add_argument("--out", type=Path, default=OUT_PDF, help="Output PDF path")
    args = p.parse_args()
    export_pdf(args.src.resolve(), args.out.resolve())


if __name__ == "__main__":
    main()
