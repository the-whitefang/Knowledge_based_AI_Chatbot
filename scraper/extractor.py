import json
import re
from bs4 import BeautifulSoup
from typing import Dict, Any, List
from .models import Link, Image

def extract_metadata(soup: BeautifulSoup) -> Dict[str, Any]:
    """
    Extracts structured metadata, title, meta description, and canonical URL
    from the original (uncleaned) soup.
    """
    meta = {
        "title": None,
        "meta_description": None,
        "canonical_url": None,
        "description_source": None,
        "structured_data": {}
    }
    
    if soup.title:
        title = ' '.join(soup.title.get_text(' ', strip=True).split())
        # A broken WordPress title template emits ``Suma Soft %`` on a known
        # subset of pages. Do not strip legitimate percentage-bearing titles.
        meta["title"] = re.sub(r"(\bSuma Soft)\s+%$", r"\1", title, flags=re.I)
        
    desc_tag = soup.find('meta', attrs={'name': re.compile(r'^description$', re.I)})
    if not desc_tag:
        desc_tag = soup.find('meta', attrs={'property': re.compile(r'^og:description$', re.I)})
    if desc_tag:
        description = ' '.join(desc_tag.get('content', '').split())
        meta["meta_description"] = description or None
        if description:
            meta["description_source"] = (
                "open_graph" if desc_tag.get("property") else "meta_description"
            )
        
    canonical_tag = soup.find('link', rel=lambda value: value and 'canonical' in value)
    if canonical_tag:
        meta["canonical_url"] = canonical_tag.get('href', '')
        
    # Extract JSON-LD
    json_lds = soup.find_all('script', type='application/ld+json')
    structured = []
    for script in json_lds:
        try:
            if script.string:
                data = json.loads(script.string)
                structured.append(data)
        except json.JSONDecodeError:
            pass
            
    meta["structured_data"] = {"json_ld": structured} if structured else {}
    
    return meta

def extract_links(soup: BeautifulSoup, base_url: str) -> List[Link]:
    """
    Extracts meaningful links from the content.
    """
    from .url_utils import normalize_url # import here to avoid circular logic
    
    links = []
    seen = set()
    for a in soup.find_all('a', href=True):
        href = a['href']
        text = a.get_text(strip=True)
        if text and not href.startswith(('javascript:', 'mailto:', 'tel:')):
            normalized = normalize_url(base_url, href)
            key = (text, normalized)
            if normalized and key not in seen:
                links.append(Link(text=text, url=normalized))
                seen.add(key)
            
    return links

def extract_images(soup: BeautifulSoup, base_url: str) -> List[Image]:
    from .url_utils import normalize_url
    images = []
    seen = set()
    for img in soup.find_all('img'):
        src = img.get('data-src') or img.get('data-lazy-src') or img.get('src')
        alt = ' '.join(img.get('alt', '').split())
        title = img.get('title', None)
        # Main-content isolation already removes site chrome. Logos remaining in
        # content (notably the Partners page) are authoritative page data.
        if not src or src.startswith('data:') or not alt:
            continue
        normalized = normalize_url(base_url, src)
        if normalized and normalized not in seen:
            images.append(Image(url=normalized, alt=alt, title=title))
            seen.add(normalized)
    return images
