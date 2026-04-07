from __future__ import annotations

import html
import subprocess
from pathlib import Path


BASE_DIR = Path(__file__).resolve().parent
SOURCE_PATH = BASE_DIR / "docs" / "lab3_report_submission.md"
HTML_PATH = BASE_DIR / "artifacts" / "lab3_report_submission.html"
DOCX_PATH = BASE_DIR / "artifacts" / "lab3_report_submission.docx"


def format_inline(text: str) -> str:
    escaped = html.escape(text)
    parts = escaped.split("`")
    if len(parts) == 1:
        return escaped
    chunks: list[str] = []
    for index, part in enumerate(parts):
        if index % 2 == 1:
            chunks.append(f"<code>{part}</code>")
        else:
            chunks.append(part)
    return "".join(chunks)


def parse_markdown(markdown_text: str) -> str:
    lines = markdown_text.splitlines()
    html_parts: list[str] = [
        "<html><head><meta charset='utf-8'>",
        "<style>",
        "body{font-family:'Times New Roman',serif;font-size:14pt;line-height:1.35;}",
        "h1,h2,h3{font-weight:bold;}",
        "h1{text-align:center;font-size:16pt;}",
        "h2{font-size:15pt;margin-top:18px;}",
        "h3{font-size:14pt;margin-top:14px;}",
        "p{margin:8px 0;}",
        "ul{margin:6px 0 6px 24px;}",
        "table{border-collapse:collapse;width:100%;margin:10px 0;font-size:11pt;}",
        "th,td{border:1px solid #000;padding:4px 6px;vertical-align:top;}",
        "th{text-align:center;font-weight:bold;}",
        "code{font-family:'Courier New',monospace;font-size:11pt;}",
        "</style></head><body>",
    ]

    in_list = False
    in_table = False

    def close_list() -> None:
        nonlocal in_list
        if in_list:
            html_parts.append("</ul>")
            in_list = False

    def close_table() -> None:
        nonlocal in_table
        if in_table:
            html_parts.append("</table>")
            in_table = False

    for line in lines:
        stripped = line.strip()
        if not stripped:
            close_list()
            close_table()
            continue

        if stripped.startswith("|") and stripped.endswith("|"):
            close_list()
            cells = [format_inline(cell.strip()) for cell in stripped.strip("|").split("|")]
            if not in_table:
                html_parts.append("<table>")
                in_table = True
            if all(set(cell.replace(":", "").replace("-", "")) == set() for cell in cells):
                continue
            tag = "th" if "<table>" in html_parts[-1] else "td"
            html_parts.append("<tr>" + "".join(f"<{tag}>{cell}</{tag}>" for cell in cells) + "</tr>")
            if tag == "th":
                html_parts[-1] = "<tr>" + "".join(f"<th>{cell}</th>" for cell in cells) + "</tr>"
            continue

        close_table()

        if stripped.startswith("- "):
            if not in_list:
                html_parts.append("<ul>")
                in_list = True
            html_parts.append(f"<li>{format_inline(stripped[2:])}</li>")
            continue

        close_list()

        if stripped.startswith("### "):
            html_parts.append(f"<h3>{format_inline(stripped[4:])}</h3>")
        elif stripped.startswith("## "):
            html_parts.append(f"<h2>{format_inline(stripped[3:])}</h2>")
        elif stripped.startswith("# "):
            html_parts.append(f"<h1>{format_inline(stripped[2:])}</h1>")
        else:
            html_parts.append(f"<p>{format_inline(stripped)}</p>")

    close_list()
    close_table()
    html_parts.append("</body></html>")
    return "\n".join(html_parts)


def main() -> None:
    markdown_text = SOURCE_PATH.read_text(encoding="utf-8")
    html_text = parse_markdown(markdown_text)
    HTML_PATH.parent.mkdir(parents=True, exist_ok=True)
    HTML_PATH.write_text(html_text, encoding="utf-8")
    subprocess.run(
        ["textutil", "-convert", "docx", str(HTML_PATH), "-output", str(DOCX_PATH)],
        check=True,
    )


if __name__ == "__main__":
    main()
