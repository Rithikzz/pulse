import logging
from bs4 import BeautifulSoup
import trafilatura
import html2text

logger = logging.getLogger(__name__)


class ContentExtractor:
    """Extracts clean text and structure from HTML pages."""

    def __init__(self):
        self.h2t = html2text.HTML2Text()
        self.h2t.body_width = 0
        self.h2t.ignore_links = False
        self.h2t.ignore_images = True
        self.h2t.ignore_tables = False
        self.h2t.unicode_snob = True
        self.h2t.mark_code = True

    def extract(self, html, url=""):
        soup = BeautifulSoup(html, 'html.parser')
        title = soup.title.string.strip() if soup.title and soup.title.string else "Untitled"

        main = self._find_main_content(soup)
        target = main or soup

        structure = self._extract_structure(target)
        text = self._extract_text(html, target)

        return {"url": url, "title": title, "text": text, "structure": structure}

    def _find_main_content(self, soup):
        selectors = [
            'main', 'article', '[role="main"]',
            '.main-content', '.content-main', '.documentation',
            '#main-content', '#content', '#main', '#docs',
            '.container', '.content', '.page-content'
        ]
        for sel in selectors:
            elements = soup.select(sel)
            if elements:
                return max(elements, key=lambda e: len(e.get_text())) if len(elements) > 1 else elements[0]

        divs = [d for d in soup.find_all('div') if len(d.get_text().strip()) > 200]
        return max(divs, key=lambda d: len(d.get_text())) if divs else None

    def _extract_structure(self, element):
        structure = {"headings": [], "lists": [], "tables": [], "code_blocks": []}
        if not element:
            return structure

        for i in range(1, 7):
            for h in element.find_all(f'h{i}'):
                structure["headings"].append({"level": i, "text": h.get_text().strip(), "id": h.get('id', '')})

        for lst in element.find_all(['ul', 'ol'], recursive=True):
            items = [li.get_text().strip() for li in lst.find_all('li', recursive=False)]
            if items:
                structure["lists"].append({"type": lst.name, "items": items[:10]})

        for table in element.find_all('table'):
            headers = [th.get_text().strip() for th in table.find_all('th')]
            rows = [[td.get_text().strip() for td in tr.find_all('td')] for tr in table.find_all('tr')]
            rows = [r for r in rows if r]
            structure["tables"].append({"headers": headers, "rows": rows[:20]})

        for code in element.find_all(['pre', 'code']):
            if code.name == 'code' and code.parent and code.parent.name == 'pre':
                continue
            structure["code_blocks"].append(code.get_text()[:500])

        return structure

    def _extract_text(self, html, element):
        try:
            traf_text = trafilatura.extract(html, include_links=True, include_formatting=True)
            if traf_text and len(traf_text) > 100:
                return traf_text
        except Exception:
            pass

        if element:
            for tag in element.find_all(["script", "style", "nav", "footer", "header"]):
                tag.extract()
            return self.h2t.handle(str(element))
        return ""
