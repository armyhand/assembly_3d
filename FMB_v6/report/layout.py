"""Build paginated Chinese reports. Chrome validates overflow before printing."""

import html
import re
from pathlib import Path

from report.book import HERE, markdown, write

CSS = """
.sheet .body {font-size:11.65pt; line-height:1.75}
.sheet .body p {margin-bottom:.82em}
.sheet h2 {font-size:1.75em; margin-bottom:.62em}
.intro {font-size:1.055em;line-height:1.72;color:#365664;font-weight:500;margin-bottom:1.2em}
.sect {color:#08746c; letter-spacing:.12em; font-weight:600; font-size:.86em; margin:0 0 .45em}
.sheet table{font-variant-numeric:tabular-nums;font-size:.90em;margin:1.05em 0}
.sheet table th,.sheet table td{padding:.49em .55em}
.sheet .dense table {font-size:.84em}
.sheet .dense td,.sheet .dense th {padding:.37em .41em}
.sheet .kicker{margin:2mm 0 3mm}
.sheet.cover h1{font-size:27pt;letter-spacing:-.03em}
.sheet.cover .summary{font-size:11.6pt;margin:5mm 0 2mm;line-height:1.82}
.sheet .stripes {margin:5mm 0 0;padding-top:5mm}
.sheet .stripes .item strong{font-size:1.58em; color:#005f5c}
.body blockquote{margin:1.16em 0;border-left:3px solid #006d68;background:#e8f4f1;padding:.9em 1.2em;font-size:.96em}
.body blockquote p:last-child{margin:0}
.body hr{border:0;border-bottom:1px solid #cedae1;margin:1.2em 0}
.body .ref {border-top:1px solid #d5dee4;margin-top:1.2em;padding-top:.82em;font-size:.80em;line-height:1.55}
.body .ref code {color:#486271}
.body img{max-width:100%}.sheet img{display:block;width:100%}
.sheet .picwrap{margin:1.2em 0 .85em}.sheet .picwrap p{margin:0}
.body p:has(img){line-height:1}
.sheet .toc a{padding:.38em 0}.sheet .toc{margin-top:3mm}
.sheet .sub{font-size:13.6pt}
.overview{display:grid;grid-template-columns:repeat(2,1fr);gap:0 6mm;font-size:.95em;margin-top:9mm}
.overview a{display:flex;align-items:center;gap:4mm;padding:.54em .3em;border-bottom:.65px solid #d5e0e4;color:#24475a}
.overview b{color:#006d68;font-weight:600;font-size:.89em}.sheet .ref p{margin:0}
.body .note p:last-child{margin-bottom:0}
.body h3:first-child{margin-top:0}
.body .tiny{font-size:.76em;line-height:1.55}
"""


def table(header, rows):
    def line(values):
        return "|" + "|".join("—" if v is None else str(v).replace("|", "&#124;") for v in values) + "|"

    data = [line(header), line(["---"] * len(header))]
    for r in rows:
        if len(r) != len(header):
            raise ValueError(f"wrong column count {r}")
        data.append(line(r))
    return "\n".join(data)


def picture(name, alt):
    return f"![{alt}](figures/{name})"


def side(text):
    return '<div class="ref">' + markdown(text) + "</div>"


def contents(labels):
    items = "".join(
        f'<a href="#p{i:02d}"><b>{i - 1:02d}</b><span>{html.escape(label)}</span><span>{i:02d}</span></a>'
        for i, label in enumerate(labels, 2)
    )
    return f'<div class="toc">{items}</div>'


def compose(source, title, section, short, target):
    text = Path(source).read_text(encoding="utf-8").strip()
    pages = re.split(r"^<!-- PAGE -->\s*\n", text, flags=re.M)
    labels = [re.search(r"^## (.+)$", p, flags=re.M).group(1) for p in pages[1:]]
    out = []
    for i, raw in enumerate(pages):
        lines = raw.strip().splitlines()
        meta = lines.pop(0).strip()
        if not (meta.startswith("<!-- ") and meta.endswith(" -->")):
            raise ValueError(meta)
        names = meta[5:-4].split(" / ")
        label = names[0]
        if i == 0:
            h = lines.pop(0).removeprefix("# ")
            subtitle = lines.pop(0).strip()
            details = lines.pop(0).split(" ｜ ")
            banner = (
                '<div class="stripes">'
                + "".join(
                    f'<div class="item"><strong>{x.split(" · ")[0]}</strong><span>{x.split(" · ")[1]}</span></div>'
                    for x in details
                )
                + "</div>"
            )
            body = f'<div class="kicker">KUKA LBR iiwa 14 R820　 /　 双指视触觉　 /　 水平固定工装</div><h1>{h}</h1><p class="sub">{subtitle}</p>'
            body += '<div class="summary">' + markdown("\n".join(lines)) + "</div>" + banner
            out.append((label, body, "cover"))
            continue
        parts = "\n".join(lines).split("\n出处　")
        p = parts[0].strip()
        p = re.sub(r"^导读　(.+)$", r'<div class="intro">\1</div>\n', p, flags=re.M)
        p = re.sub(
            r"^!\[(.*?)\]\(figures/([^)]+)\)$",
            r'<figure><img alt="\1" src="figures/\2"/><figcaption>\1</figcaption></figure>\n',
            p,
            flags=re.M,
        )
        body = f'<div class="sect">{i:02d}　 /　{label}</div>' + markdown(p)
        body = body.replace("<p>@目录</p>", contents(labels))
        if len(parts) > 1:
            body += side(parts[1].strip())
        if "compact" in names:
            body = '<div class="dense">' + body + "</div>"
        out.append((label, body, ""))
    extra = ""
    if section == "策略与实现":
        extra = """
        :is(#p04,#p06,#p07,#p08,#p09,#p10,#p11,#p13,#p14,#p15,#p19,#p21)
        table :is(th,td):first-child {white-space:nowrap}
        """
    if section == "实验结果":
        extra = """
        #p02 table :is(th,td):first-child {white-space:nowrap; width:8.2em}
        #p02 table :is(th,td):last-child {white-space:nowrap; width:5.7em}
        """
    if section == "停机分析":
        extra = """
        #p01 table :is(th,td):nth-child(2) {white-space:nowrap}
        #p02 table :is(th,td):not(:last-child),#p04 table :is(th,td),#p06 table :is(th,td) {white-space:nowrap}
        #p06 .body table {font-size:.84em}
        #p08 table :is(th,td):first-child {width:9.5em}
        .body p:has(.katex) {text-align:left}
        """
    write(Path(target), title, out, section, short, CSS + extra)


if __name__ == "__main__":
    import sys

    titles = {
        "control": ("完整控制策略报告", "策略与实现", "控制策略 · 交替探索与装配"),
        "run": ("代码运行报告", "运行与归档", "代码运行 · 水平 FMB_small"),
        "results": ("实验结果分析报告", "实验结果", "结果分析 · 环境种子 10–29"),
        "failures": ("未完成种子原因与改进方案", "停机分析", "故障分析附报告 · 水平 FMB_small"),
    }
    key = sys.argv[1]
    compose(HERE / f"{key}.md", *titles[key], sys.argv[2])
