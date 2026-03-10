import requests
from bs4 import BeautifulSoup
from urllib.parse import urljoin, urlparse
import logging
import time

logger = logging.getLogger(__name__)


class DocumentationCrawler:
    """Crawls documentation websites using BFS with depth limiting."""

    def __init__(self, max_pages=50, delay=0.5, max_depth=1):
        self.max_pages = max_pages
        self.delay = delay
        self.max_depth = max_depth
        self.visited = set()
        self.headers = {"User-Agent": "PulseAI Documentation Crawler/1.0"}

    def is_valid_url(self, url, base_url):
        if not url:
            return False
        base_domain = urlparse(base_url).netloc
        url_domain = urlparse(url).netloc
        skip_exts = ['.pdf', '.jpg', '.png', '.gif', '.svg', '.mp4', '.zip', '.css', '.js', '.ico']
        if any(url.lower().endswith(ext) for ext in skip_exts):
            return False
        skip_paths = ['/cdn-cgi/', '/wp-content/uploads/', '/static/js/', '/static/css/', '/assets/']
        if any(p in url for p in skip_paths):
            return False
        return url_domain == base_domain or url_domain.endswith('.' + base_domain)

    def extract_links(self, html, base_url, current_depth):
        if current_depth >= self.max_depth:
            return []
        soup = BeautifulSoup(html, 'html.parser')
        links = []
        for a_tag in soup.find_all('a', href=True):
            href = a_tag['href']
            if not href or href.startswith('javascript:') or href == '#':
                continue
            full_url = urljoin(base_url, href).split('#')[0]
            if self.is_valid_url(full_url, base_url) and full_url not in self.visited:
                links.append(full_url)
        return list(set(links))

    def fetch_page(self, url):
        try:
            response = requests.get(url, headers=self.headers, timeout=15)
            response.raise_for_status()
            return response.text
        except Exception as e:
            logger.error(f"Failed to fetch {url}: {e}")
            return None

    def crawl(self, start_url, progress_callback=None):
        """Crawl starting from start_url. Returns dict of {url: html_content}."""
        self.visited = set()
        queue = [(start_url, 0)]
        pages = {}

        while queue and len(self.visited) < self.max_pages:
            url, depth = queue.pop(0)
            if url in self.visited:
                continue

            logger.info(f"Crawling [depth={depth}]: {url}")
            self.visited.add(url)

            html = self.fetch_page(url)
            if html:
                pages[url] = html
                if depth < self.max_depth:
                    links = self.extract_links(html, start_url, depth)
                    doc_patterns = ['article', 'doc', 'help', 'guide', 'faq', 'tutorial', 'api', 'reference']
                    links.sort(key=lambda u: 0 if any(p in u.lower() for p in doc_patterns) else 1)
                    for link in links:
                        if link not in self.visited:
                            queue.append((link, depth + 1))

                if progress_callback:
                    progress_callback(len(self.visited), min(len(self.visited) + len(queue), self.max_pages))

            time.sleep(self.delay)

        logger.info(f"Crawling complete: {len(pages)} pages fetched")
        return pages
