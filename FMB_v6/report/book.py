"""Prepare printable A4 pages from local, versioned project texts."""

import html
import re
from pathlib import Path

from markdown_it import MarkdownIt

HERE = Path(__file__).parent.resolve()
BASE = HERE.parent
MD = MarkdownIt("commonmark", {"html": True}).enable("table")


def markdown(text):
    formulas = []

    def store(m):
        formulas.append(m[0])
        mark = f"MATHCOMPONENT{len(formulas):03d}MATH"
        return "\n\n" + mark + "\n\n" if m[0].startswith(r"\[") else mark

    text = re.sub(r"\\\[.*?\\\]|\\\(.*?\\\)", store, text, flags=re.S)
    # Markdown tables reserve the pipe separator even inside code spans.
    text = re.sub(
        r"`[^`\n]+`", lambda m: m[0].replace("|", "TEXTVERTICALBARMARK") if "|" in m[0] else m[0], text
    )
    body = MD.render(text).replace("TEXTVERTICALBARMARK", "|")
    for j, m in enumerate(formulas, 1):
        display = m.startswith(r"\[")
        tag = f"MATHCOMPONENT{j:03d}MATH"
        if display:
            tag = "<p>" + tag + "</p>"
        fmt = (
            '<div class="eq" data-math="display">{}</div>'
            if display
            else '<span data-math="inline">{}</span>'
        )
        body = body.replace(tag, fmt.format(html.escape(m[2:-2].strip())))
    if "MATHCOMPONENT" in body:
        raise ValueError("an equation was not rendered as an independent paragraph")
    return body


def note(body, warning=False):
    return '<div class="note' + (" warn" if warning else "") + '">' + body + "</div>"


def figure(name, caption="", style=""):
    return (
        f'<figure style="{style}"><img src="figures/{name}" />'
        + (f"<figcaption>{caption}</figcaption>" if caption else "")
        + "</figure>"
    )


def sheet(i, n, body, section, title, side="", extra=""):
    return f"""<article id="p{i:02d}" class="sheet {extra}">
      <header class="top"><div class="brand">FMB_small　<span>/　{section}</span></div><div>{side}</div></header>
      <main class="body">{body}</main>
      <footer class="btm"><span>{title}</span><span class="folio"><strong>{i:02d}</strong>　/　{n:02d}</span></footer>
    </article>"""


def write(target, title, pages, section, short, css=""):
    parts = []
    for i, (label, page, extra) in enumerate(pages, 1):
        parts.append(sheet(i, len(pages), page, section, short, label, extra))
    doc = f'''<!doctype html><html lang="zh-CN"><head><meta charset="UTF-8"><title>{title}</title>
    <base href="{HERE.as_uri()}/"><link rel="stylesheet" href="print.css"><style>{css}</style></head>
    <body>{"".join(parts)}</body></html>'''
    # Resolve graphic URLs explicitly to preserve intradocument links in the PDF.
    doc = (
        doc.replace(f'<base href="{HERE.as_uri()}/">', "")
        .replace('href="print.css"', f'href="{HERE.as_uri()}/print.css"')
        .replace('src="figures/', f'src="{HERE.as_uri()}/figures/')
    )
    target.write_text(doc, encoding="utf-8")
