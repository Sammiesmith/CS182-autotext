import requests
from bs4 import BeautifulSoup
import html2text
import pypandoc
pypandoc.download_pandoc()

def fetch_html(url):
    resp = requests.get(url)
    resp.raise_for_status()
    return resp.text

def html_to_markdown_with_math(html: str) -> str:
    """
    Convert HTML to Markdown, preserving LaTeX math in \( ... \) and \[ ... \].
    """
    # First, get rid of scripts/styles
    soup = BeautifulSoup(html, "html.parser")
    for tag in soup(["script", "style", "img"]):  # remove images if you don’t want them
        tag.decompose()
    
    # Optionally, wrap math tags so conversion doesn’t break them
    # Sometimes html2text will mangle `\(` and `\)`; you may need to temporarily protect them.
    text_maker = html2text.HTML2Text()
    text_maker.ignore_links = False
    text_maker.body_width = 0  # no wrapping
    markdown = text_maker.handle(str(soup))
    
    # Postprocess: Ensure LaTeX math stays as is
    # (You might need regex tweaks depending on how html2text handles backslashes.)
    return markdown

def save_to_file(content: str, path: str):
    with open(path, "w", encoding="utf-8") as f:
        f.write(content)

if __name__ == "__main__":
    url = "https://jeremybernste.in/writing/deriving-muon"
    html = fetch_html(url)
    md = html_to_markdown_with_math(html)
    save_to_file(md, "C:/Users/sammi/CS182-autotext/data/lecture_6/lecture_6_research_paper3/deriving_muon.md")
    output = pypandoc.convert_file(
    'C:/Users/sammi/CS182-autotext/data/lecture_6/lecture_6_research_paper3/deriving_muon.md',
    'latex',
    outputfile='C:/Users/sammi/CS182-autotext/data/lecture_6/lecture_6_research_paper3/deriving_muon.tex'
)
    print("Saved to deriving_muon.tex")
