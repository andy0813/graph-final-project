"""web/template.html + web/data.json -> docs/index.html (one self-contained file for GitHub Pages)."""
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent


def main():
    page = (ROOT / "web" / "template.html").read_text(encoding="utf-8")
    data = (ROOT / "web" / "data.json").read_text(encoding="utf-8")
    assert page.count("/*DATA*/null") == 1
    out = ROOT / "docs" / "index.html"
    out.write_text(page.replace("/*DATA*/null", data.replace("</", "<\\/")), encoding="utf-8")
    (ROOT / "docs" / ".nojekyll").touch()
    print("wrote", out, out.stat().st_size, "bytes")


if __name__ == "__main__":
    main()
