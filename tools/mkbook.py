"""MkDocs hook: adds the book layer (plain-words start cards, book comparison, book map, glossary) to every chapter.

The texts are plain files in course/ (see booklayer.py for the format). The build stops if one of them is incomplete.
"""
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "tools"))
from booklayer import Layer  # noqa: E402

LAYER = Layer(ROOT / "docs" / "chapters", data=ROOT / "course", noun="chapter")
ANCHOR: dict = {}                                   # section number -> anchor in the rendered page


def depth(page) -> str:
    return "../" * page.url.strip("/").count("/") + ("../" if page.url.strip("/") else "")


def on_page_markdown(md, page, config, files):
    src = page.file.src_uri
    if src.startswith("chapters/"):
        return LAYER.augment(Path(src).stem, md, "../../", "book-map/")
    if src == "book-map.md":
        return md + "\n\n" + LAYER.map_intro() + '\n\n<div id="bl-map"></div>\n'
    if src == "glossary.md":
        return md + "\n\n" + LAYER.glossary_html() + "\n"
    return md.replace("<!-- books -->", LAYER.home("book-map/")) if src == "index.md" else md


def on_page_content(html, page, config, files):
    if page.file.src_uri.startswith("chapters/"):
        for i, n in re.findall(r'<h2 id="([^"]+)">\s*(\d+\.\d+)\s', html):
            ANCHOR[n] = i
    if page.file.src_uri not in ("index.md", "book-map.md"):
        html += LAYER.footer(depth(page), "book-map/")
    return html


def on_post_page(output, page, config):
    if page.file.src_uri == "book-map.md":
        def slug(mid, title):
            return f"../chapters/{mid}/" + (f"#{ANCHOR[title.split()[0]]}" if title else "")
        output = output.replace('<div id="bl-map"></div>', LAYER.map_html(slug))
    r = depth(page)
    return re.sub(r"<body ", f'<body data-root="{r}" data-glossary="{r}glossary/" ', output, count=1)


def on_post_build(config):
    d = Path(config["site_dir"]) / "javascripts"
    d.mkdir(parents=True, exist_ok=True)
    (d / "bl-glossary.js").write_text(LAYER.glossary_js())
