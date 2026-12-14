"""Convert a Markdown file to PDF using the Edge or Chrome you already have installed.

    pip install markdown                      (one time)
    python make_pdf.py                        -> MILESTONE_REPORT.pdf from MILESTONE_REPORT.md
    python make_pdf.py REPORT.md              -> REPORT.pdf

Images and links are resolved relative to the .md file's folder.
"""
import os
import pathlib
import subprocess
import sys
import tempfile

import markdown

BROWSERS = [
    r"C:\Program Files (x86)\Microsoft\Edge\Application\msedge.exe",
    r"C:\Program Files\Microsoft\Edge\Application\msedge.exe",
    r"C:\Program Files\Google\Chrome\Application\chrome.exe",
    r"C:\Program Files (x86)\Google\Chrome\Application\chrome.exe",
]

CSS = """
@page { size: Letter; margin: 0.7in; }
body { font-family: Georgia, 'Times New Roman', serif; font-size: 10.5pt; line-height: 1.38; color: #111; }
h1 { font-size: 19pt; margin: 0 0 4pt; }
h2 { font-size: 14pt; margin-top: 16pt; border-bottom: 1px solid #999; padding-bottom: 2pt; }
h3 { font-size: 11.5pt; margin: 12pt 0 3pt; }
table { border-collapse: collapse; margin: 6pt 0; font-size: 9pt; width: 100%; page-break-inside: avoid; }
th, td { border: 1px solid #888; padding: 2.5pt 5pt; text-align: left; vertical-align: top; }
th { background: #eee; }
pre { background: #f4f4f4; padding: 6pt; font-size: 8.8pt; page-break-inside: avoid; white-space: pre-wrap; }
code { font-family: Consolas, monospace; font-size: 9pt; }
img { max-width: 100%; page-break-inside: avoid; }
p { margin: 4pt 0; } li { margin: 2pt 0; } hr { border: 0; border-top: 1px solid #ccc; }
"""


def main():
    here = os.path.dirname(os.path.abspath(__file__))
    src = os.path.abspath(sys.argv[1] if len(sys.argv) > 1 else os.path.join(here, "MILESTONE_REPORT.md"))
    out = os.path.splitext(src)[0] + ".pdf"
    browser = next((b for b in BROWSERS if os.path.exists(b)), None)
    if not browser:
        sys.exit("Could not find Edge or Chrome. Open the .md in VS Code and use a Markdown-to-PDF extension instead.")

    with open(src, encoding="utf-8") as f:
        body = markdown.markdown(f.read(), extensions=["tables", "fenced_code"])
    base = pathlib.Path(os.path.dirname(src)).as_uri() + "/"      # percent-encodes spaces
    title = os.path.splitext(os.path.basename(src))[0]
    html = (f"<!doctype html><meta charset='utf-8'><base href='{base}'>"
            f"<title>{title}</title><style>{CSS}</style>{body}")
    # temp HTML lives next to the .md so relative image paths keep working in the browser
    with tempfile.NamedTemporaryFile("w", suffix=".html", dir=os.path.dirname(src),
                                     delete=False, encoding="utf-8") as tmp:
        tmp.write(html)
        tmp_path = tmp.name
    if os.path.exists(out):
        os.remove(out)                      # so a stale PDF can never be mistaken for a fresh one
    # a private browser profile: if Edge/Chrome is already open, a headless request without its own
    # profile gets handed to the running window and no PDF is written
    with tempfile.TemporaryDirectory() as profile:
        try:
            subprocess.run([browser, "--headless=new", "--disable-gpu", "--no-pdf-header-footer",
                            f"--user-data-dir={profile}", f"--print-to-pdf={out}",
                            pathlib.Path(tmp_path).as_uri()],
                           check=True, capture_output=True, timeout=120)
        finally:
            os.remove(tmp_path)
    if not os.path.exists(out):
        sys.exit("The browser ran but no PDF was written. Close all Edge/Chrome windows and try again.")
    print("wrote", out)


if __name__ == "__main__":
    main()
