"""Build report/report.pdf from report/report.md (Markdown -> HTML -> PDF with headless Chrome or Edge).

Usage:  python report/build_report.py
Needs:  pip install markdown ; Google Chrome or Microsoft Edge installed.
"""
from pathlib import Path
import shutil
import subprocess
import markdown

HERE = Path(__file__).resolve().parent
CSS = """
@page { size: A4; margin: 16mm 15mm 16mm 15mm; }
body { font-family: "Segoe UI", Calibri, Arial, sans-serif; font-size: 10pt; line-height: 1.38; color: #111; }
h1 { font-size: 17pt; margin: 0 0 4px 0; }
h2 { font-size: 12.5pt; margin: 14px 0 5px 0; border-bottom: 1px solid #999; padding-bottom: 2px;
     break-after: avoid; }
p { margin: 5px 0; text-align: justify; }
.title { text-align: center; margin-bottom: 8px; }
.sub { font-size: 12pt; margin: 2px 0; text-align: center; }
.authors { font-size: 9pt; color: #333; margin: 2px 0; text-align: center; }
.abstract { border: 1px solid #bbb; background: #f6f6f6; padding: 4px 10px; margin: 8px 0; }
table { border-collapse: collapse; margin: 6px auto; font-size: 8.8pt; break-inside: avoid; }
th, td { border-bottom: 1px solid #ccc; padding: 2px 7px; }
th { border-bottom: 1.5px solid #333; background: #f0f0f0; }
figure { margin: 6px auto; text-align: center; break-inside: avoid; }
figure img { max-width: 100%; }
figcaption { font-size: 8.5pt; color: #333; margin-top: 2px; }
.two { display: flex; gap: 10px; align-items: flex-start; break-inside: avoid; }
.two figure { flex: 1; margin: 4px 0; }
.two figure img { width: 100%; }
code { font-size: 8.8pt; background: #f2f2f2; padding: 0 2px; }
"""


def find_browser():
    candidates = [
        r"C:\Program Files\Google\Chrome\Application\chrome.exe",
        r"C:\Program Files (x86)\Microsoft\Edge\Application\msedge.exe",
        "google-chrome", "chromium", "chromium-browser", "msedge",
    ]
    for c in candidates:
        if Path(c).exists() or shutil.which(c):
            return c
    raise SystemExit("Chrome or Edge not found: open report/report.html in a browser and print to PDF.")


def main():
    md = (HERE / "report.md").read_text(encoding="utf-8")
    body = markdown.markdown(md, extensions=["tables", "md_in_html"])
    html = (f"<!DOCTYPE html><html><head><meta charset='utf-8'><title>Report</title>"
            f"<style>{CSS}</style></head><body>{body}</body></html>")
    out_html = HERE / "report.html"
    out_html.write_text(html, encoding="utf-8")
    out_pdf = HERE / "report.pdf"
    subprocess.run([find_browser(), "--headless=new", "--disable-gpu", "--no-pdf-header-footer",
                    f"--print-to-pdf={out_pdf}", out_html.as_uri()], check=True,
                   stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    print("written:", out_pdf)


if __name__ == "__main__":
    main()
