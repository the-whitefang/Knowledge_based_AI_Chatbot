import logging
import re
from bs4 import BeautifulSoup
from typing import List, Set
from urllib.parse import urljoin
import xml.etree.ElementTree as ET
from collections import deque
from typing import Tuple

from .config import Config
from .downloader import Downloader
from .selenium_fetcher import SeleniumFetcher
from .url_utils import normalize_url, is_valid_url, get_category_from_url
from .cleaner import clean_html
from .dom_extractor import extract_page_dom
from .extractor import extract_metadata, extract_links, extract_images
from .parser import parse_html_hierarchy, extract_tables
from .models import ScrapedPage, ScrapeMetadata, Section
from .storage import save_raw_html, save_structured_data, append_to_manifest

logger = logging.getLogger(__name__)


def promote_root_section(sections, title: str) -> bool:
    """Eliminate synthetic Root sections while preserving pre-heading text."""
    if not sections or sections[0].heading != "Root":
        return False
    root = sections[0]
    heading = re.sub(r"\s*[-|]\s*Suma Soft\s*$", "", title, flags=re.I).strip()
    if len(sections) == 1:
        if len(root.content.strip()) < 80 or not heading:
            return False
        root.heading = heading
        root.level = 1
        return True
    first_real = sections[1]
    if first_real.level == 1:
        first_real.content = f"{root.content.strip()}\n\n{first_real.content.strip()}".strip()
        sections.pop(0)
        return False
    if heading:
        sections[:] = [
            Section(
                heading=heading,
                level=1,
                content=root.content.strip(),
                subsections=sections[1:],
            )
        ]
        return True
    return False


def derive_description(sections, limit: int = 300) -> str:
    """Derive a concise fallback description from authoritative body content."""
    blocks = []

    def visit(items):
        for section in items:
            if section.content and section.content.strip():
                blocks.append(section.content.strip())
            visit(section.subsections)

    visit(sections)
    text = re.sub(r"\s+", " ", " ".join(blocks)).strip()
    if len(text) <= limit:
        return text
    shortened = text[: limit + 1].rsplit(" ", 1)[0].rstrip(" ,;:")
    return shortened + "…"


def requires_dynamic_render(clean_soup: BeautifulSoup) -> bool:
    """Detect genuinely empty client-rendered shells, not legitimate thin pages."""
    text_length = len(clean_soup.get_text(" ", strip=True))
    meaningful_images = sum(
        1 for image in clean_soup.find_all("img")
        if str(image.get("alt") or "").strip()
    )
    headings = len(clean_soup.find_all(["h1", "h2", "h3", "h4", "h5", "h6"]))
    return text_length < 500 and meaningful_images < 3 and headings <= 1


def extract_sitemap_locations(xml_text: str) -> Tuple[List[str], List[str]]:
    """Return direct page URLs and child-sitemap URLs from an XML sitemap.

    Only the direct ``loc`` child of each ``url``/``sitemap`` entry is used. This
    intentionally excludes nested image/video ``loc`` elements.
    """
    root = ET.fromstring(xml_text.encode("utf-8"))
    root_type = root.tag.rsplit("}", 1)[-1]
    page_urls: List[str] = []
    sitemap_urls: List[str] = []
    for entry in list(root):
        loc = next(
            (
                child.text.strip()
                for child in list(entry)
                if child.tag.rsplit("}", 1)[-1] == "loc" and child.text
            ),
            None,
        )
        if not loc:
            continue
        if root_type == "sitemapindex":
            sitemap_urls.append(loc)
        elif root_type == "urlset":
            page_urls.append(loc)
    return page_urls, sitemap_urls

class Crawler:
    def __init__(self):
        self.downloader = Downloader()
        self.selenium_fetcher = SeleniumFetcher()
        self.visited_urls: Set[str] = set()
        self.queue: List[str] = []
        
        self.stats = {
            "total_urls_discovered": 0,
            "total_urls_attempted": 0,
            "total_urls_success": 0,
            "total_urls_failed": 0,
            "total_selenium_required": 0,
            "total_selenium_success": 0,
            "total_duplicates_skipped": 0
        }

    def _discover_from_sitemap(self):
        sitemap_queue = deque(Config.SITEMAP_URLS)
        visited_sitemaps = set()
        discovered_urls = set(self.queue)

        while sitemap_queue:
            sitemap_url = sitemap_queue.popleft()
            if sitemap_url in visited_sitemaps:
                continue
            visited_sitemaps.add(sitemap_url)
            logger.info("Discovering URLs from sitemap: %s", sitemap_url)
            xml_text, status, err = self.downloader.fetch(sitemap_url)
            if not xml_text or status != 200:
                logger.warning("Failed to fetch sitemap %s: %s", sitemap_url, err)
                continue
            try:
                page_urls, child_sitemaps = extract_sitemap_locations(xml_text)
            except ET.ParseError as exc:
                logger.error("Failed to parse sitemap %s: %s", sitemap_url, exc)
                continue

            sitemap_queue.extend(child_sitemaps)
            for raw_url in page_urls:
                url = normalize_url(Config.BASE_URL, raw_url)
                if (
                    is_valid_url(url)
                    and url not in self.visited_urls
                    and url not in discovered_urls
                ):
                    self.queue.append(url)
                    discovered_urls.add(url)
                    self.stats["total_urls_discovered"] += 1

        if not self.queue:
            logger.warning("No sitemap URLs discovered; falling back to the homepage.")
            self.queue.append(Config.BASE_URL)
            self.stats["total_urls_discovered"] += 1
        logger.info("Discovered %d indexable URLs from sitemaps.", len(self.queue))

    def process_page(self, url: str):
        self.stats["total_urls_attempted"] += 1
        self.visited_urls.add(url)
        
        # 1. Primary method: Requests
        html, status, err = self.downloader.fetch(url)
        requests_html = html
        fetch_method = "requests"
        fallback_reason = None
        
        needs_selenium = False
        if not html:
            if status not in [404, 403, 410, 500]:
                needs_selenium = True
                fallback_reason = f"Requests failed: {err}"
        else:
            # 2. Extract and check if we need Selenium fallback
            soup = BeautifulSoup(html, 'lxml')
            
            # We clean the html FIRST to see how much real text we have
            clean_soup = clean_html(soup)
            if requires_dynamic_render(clean_soup) and status not in [404, 403, 410, 500]:
                needs_selenium = True
                fallback_reason = "Content appears to be an unrendered client-side shell"

        # 3. Selenium Fallback
        if needs_selenium and Config.SELENIUM_ENABLED:
            logger.info(f"Using Selenium fallback for {url}. Reason: {fallback_reason}")
            self.stats["total_selenium_required"] += 1
            sel_html, sel_err = self.selenium_fetcher.fetch(url)
            
            if sel_html:
                html = sel_html
                fetch_method = "selenium"
                self.stats["total_selenium_success"] += 1
                status = 200 # Assume OK if selenium loaded it
            else:
                if requests_html:
                    logger.warning(
                        "Selenium fallback failed for %s; retaining valid requests HTML: %s",
                        url,
                        sel_err,
                    )
                    html = requests_html
                    fallback_reason = f"Selenium fallback failed; retained requests HTML: {sel_err}"
                else:
                    logger.error(f"Selenium also failed for {url}: {sel_err}")
                    self._record_failure(url, fetch_method, status, f"Selenium fallback failed: {sel_err}")
                    return
                
        if not html:
            self._record_failure(url, fetch_method, status, err or "No HTML retrieved")
            return

        # 4. Save Raw HTML
        save_raw_html(url, html, fetch_method)
        
        # 5. Extraction
        soup = BeautifulSoup(html, 'lxml')
        
        meta = extract_metadata(soup)
        declared_canonical = normalize_url(Config.BASE_URL, meta["canonical_url"]) if meta["canonical_url"] else None
        if declared_canonical and is_valid_url(declared_canonical):
            canonical_url = declared_canonical
            canonical_url_source = "html"
        else:
            canonical_url = normalize_url(Config.BASE_URL, url)
            canonical_url_source = "request_url"
        discovery_links = extract_links(soup, Config.BASE_URL)

        # 6. Select primary content, extract relationships, then prune boilerplate.
        dom = extract_page_dom(soup, Config.BASE_URL)
        clean_soup = dom.content_soup

        # Store only content-local relationships and media, never global menus.
        links = extract_links(clean_soup, Config.BASE_URL)
        images = extract_images(clean_soup, Config.BASE_URL)
        tables = extract_tables(clean_soup)
        
        # 7. Parsing structural hierarchy
        sections = parse_html_hierarchy(clean_soup)
        
        # Add new URLs to queue
        for link in discovery_links:
            if is_valid_url(link.url) and link.url not in self.visited_urls and link.url not in self.queue:
                self.queue.append(link.url)
                self.stats["total_urls_discovered"] += 1

        # Build Page object
        cat, subcat = get_category_from_url(url)
        used_title_heading = promote_root_section(sections, meta["title"] or "")
        
        # Count extracted text length
        def get_sec_length(sec):
            return len(sec.content) + sum(get_sec_length(s) for s in sec.subsections)
            
        text_length = sum(get_sec_length(s) for s in sections)
        description = meta["meta_description"]
        description_source = meta["description_source"]
        if not description:
            description = derive_description(sections)
            description_source = "derived_from_body" if description else None
        
        page = ScrapedPage(
            url=url,
            title=meta["title"],
            canonical_url=canonical_url,
            canonical_url_source=canonical_url_source,
            meta_description=description,
            category=cat,
            subcategory=subcat,
            sections=sections,
            links=links,
            images=images,
            tables=tables,
            related_content=dom.related_content,
            structured_metadata=meta["structured_data"],
            metadata=ScrapeMetadata(
                fetch_method=fetch_method,
                http_status=status,
                fallback_reason=fallback_reason,
                response_length=len(html),
                extracted_text_length=text_length,
                content_selection_strategy=dom.selection_strategy,
                heading_source="metadata_title" if used_title_heading else "dom",
                description_source=description_source,
            )
        )
        
        # Save structured data
        page_dict = page.to_dict()
        save_structured_data(url, page_dict)
        
        # Append to manifest
        self._record_success(url, page_dict)
        self.stats["total_urls_success"] += 1
        logger.info(f"Successfully scraped {url} ({text_length} chars extracted)")

    def _record_success(self, url: str, page_dict: dict):
        manifest_entry = {
            "url": url,
            "canonical_url": page_dict.get("canonical_url"),
            "status": "success",
            "http_status": page_dict["metadata"]["http_status"],
            "content_type": "text/html",
            "fetch_method": page_dict["metadata"]["fetch_method"],
            "fallback_reason": page_dict["metadata"].get("fallback_reason"),
            "text_length": page_dict["metadata"]["extracted_text_length"]
        }
        append_to_manifest(manifest_entry)

    def _record_failure(self, url: str, fetch_method: str, status: int, error: str):
        self.stats["total_urls_failed"] += 1
        manifest_entry = {
            "url": url,
            "status": "failed",
            "http_status": status,
            "fetch_method": fetch_method,
            "error": error
        }
        append_to_manifest(manifest_entry)

    def run(self, max_pages: int = Config.MAX_PAGES, discover: bool = True):
        logger.info("Starting crawler...")
        if discover:
            self._discover_from_sitemap()
        elif not self.queue:
            raise ValueError("Crawler discovery is disabled but no seed URLs were supplied")
        
        pages_processed = 0
        while self.queue and pages_processed < max_pages:
            url = self.queue.pop(0)
            if url in self.visited_urls:
                self.stats["total_duplicates_skipped"] += 1
                continue
                
            self.process_page(url)
            pages_processed += 1
            
        self.selenium_fetcher.close()
        logger.info(f"Crawl finished. Processed {pages_processed} pages.")
        return self.stats
