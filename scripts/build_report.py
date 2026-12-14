"""Compile REPORT.md with Pandoc and pdfLaTeX. The optional zip is Overleaf-ready."""
from __future__ import annotations

import argparse
from pathlib import Path
import re
import shutil
import subprocess
import tempfile
import zipfile

from pypdf import PdfReader

ROOT = Path(__file__).resolve().parents[1]
STYLE = ROOT / "paper/neurips_2024.sty"
START = r"""\documentclass{article}
\usepackage[preprint,nonatbib]{neurips_2024}
\usepackage[T1]{fontenc}
\usepackage[utf8]{inputenc}
\DeclareUnicodeCharacter{2212}{\ensuremath{-}}
\DeclareUnicodeCharacter{2192}{\ensuremath{\rightarrow}}
\usepackage{amsmath,amssymb,booktabs,microtype,graphicx}
\usepackage[hidelinks]{hyperref}
\setlength{\heavyrulewidth}{.65pt}
\setlength{\lightrulewidth}{.35pt}
\makeatletter
\renewcommand{\@noticestring}{NLP: Self-supervised Models. Final project report, Johns Hopkins University.}
\makeatother
\setlength{\emergencystretch}{1em}
"""


def convert(md: str, folder: Path) -> str:
    """Keep Markdown as the only manuscript. Defer prose, links and math to Pandoc."""
    blocks = re.split(r"\n\s*\n", md.strip())
    title, authors, school, abstract, summary, *rest = blocks
    assert title.startswith("# Custom project") and abstract == "## Abstract"
    prose = []

    def inline(s):
        prose.append(s)
        return f"<<BLOCK{len(prose)-1}>>"

    tex = [START, r"\title{" + inline(title[2:]) + "}",
           r"\author{" + r"\qquad ".join(inline(a) for a in authors.split(" · ")) +
           r"\\\normalfont " + inline(school) + "}", r"\begin{document}", r"\maketitle",
           r"\begin{abstract}", inline(summary), r"\end{abstract}"]
    for block in rest:
        if block == "<!-- page -->":
            tex.append(r"\clearpage")
        elif block.startswith("## "):
            heading = block[3:]
            if heading.startswith("Appendix "):
                tex.append(r"\section*{" + inline(heading) + "}")
            elif heading in ("References", "Contributions"):
                tex.append(r"\section*{" + heading + "}")
            else:
                tex.append(r"\section{" + inline(re.sub(r"^\d+\s+", "", heading)) + "}")
        elif block.startswith("### "):
            tex.append(r"\subsection{" + inline(re.sub(r"^\d+\.\d+\s+", "", block[4:])) + "}")
        elif block.startswith("!["):
            image = re.fullmatch(r"!\[.+?\]\(([^)]+)\)", block).group(1)
            path = (ROOT / image).with_suffix(".pdf")
            shutil.copy(path, folder / path.name)
            tex.append(r"\par\smallskip\noindent\includegraphics[width=\linewidth]{" + path.name + r"}\par")
        elif block.startswith("|"):
            rows = [line.strip("|").split("|") for line in block.splitlines()]
            n = len(rows[0])
            assert all(len(row) == n for row in rows)
            cols = "".join("r" if col.strip().endswith(":") else "l" for col in rows[1])
            tex.append(r"\par{\renewcommand{\arraystretch}{1.17}"
                       r"\setlength{\tabcolsep}{4pt}\noindent\begin{tabular*}{\linewidth}"
                       r"{@{\extracolsep{\fill}}" + cols + r"@{}}\toprule")
            for index, row in enumerate(rows):
                if index == 1:
                    tex.append(r"\midrule")
                    continue
                cells = [inline(s.strip()) for s in row]
                if index > 2 and rows[0][0].strip() == "Classifier" and row[0] != rows[index-1][0]:
                    tex.append(r"\addlinespace[3pt]")
                tex.append(" & ".join(cells) + r" \\")
            tex.append(r"\bottomrule\end{tabular*}\par}\smallskip")
        elif block.startswith(("**Table ", "**Figure ")):
            tex.append(r"{\noindent " + inline(block) + r"\par}")
        elif re.match(r"^\[\d+\] ", block):
            tex.append(r"{\small\hangindent=1.6em " + inline(block) + r"\par}")
        else:
            tex.append(inline(block) + r"\par")
    tex.append(r"\end{document}")
    sep = "\n\nPANDOCBLOCKSEPARATOR\n\n"
    rendered = subprocess.run(["pandoc", "-f", "markdown-implicit_figures", "-t", "latex", "--wrap=none"],
                              input=sep.join(prose), capture_output=True, text=True, check=True).stdout
    fragments = rendered.strip().split(sep)
    assert len(fragments) == len(prose)
    return re.sub(r"<<BLOCK(\d+)>>", lambda m: fragments[int(m[1])], "\n".join(tex))


def build(src=ROOT / "REPORT.md", out=ROOT / "pdf/REPORT.pdf", archive=None):
    with tempfile.TemporaryDirectory() as tmp:
        work = Path(tmp)
        (work / "report.tex").write_text(convert(src.read_text(), work))
        shutil.copy(STYLE, work)
        files = sorted(work.iterdir())
        for _ in range(2):
            proc = subprocess.run(["pdflatex", "-halt-on-error", "-interaction=nonstopmode", "-no-shell-escape",
                                   "report.tex"], cwd=work, stdout=subprocess.PIPE, text=True, errors="replace")
            if proc.returncode:
                raise RuntimeError(proc.stdout[-1800:])
        log = (work / "report.log").read_text(errors="replace")
        overflows = re.findall(r"Overfull [^\n]+", log)
        doc = PdfReader(work / "report.pdf")
        pages = [p.extract_text().strip() for p in doc.pages]
        for num, page in enumerate(pages, 1):
            print(f"{num} ({len(page.split())} words) {page[:36]!r} ... {page[-42:]!r}")
        body = next(i for i, p in enumerate(pages) if p.startswith("References"))
        appendix = next((i for i, p in enumerate(pages) if p.startswith("Appendix ")), len(pages))
        extra = len(pages) - appendix
        if overflows or body > 8 or "Contributions" not in "".join(pages[:body]):
            raise ValueError(f"Check page budget and typesetting ({body} main pages): {overflows}")
        out.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy(work / "report.pdf", out)
        if archive:
            archive.parent.mkdir(parents=True, exist_ok=True)
            with zipfile.ZipFile(archive, "w", compression=zipfile.ZIP_DEFLATED) as bundle:
                for item in files:
                    bundle.write(item, item.name)
        print(f"Wrote {out} ({body} main pages, {extra} appendix, {len(pages)} total).")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--zip", type=Path, help="Save standalone LaTeX sources.")
    build(archive=parser.parse_args().zip)
