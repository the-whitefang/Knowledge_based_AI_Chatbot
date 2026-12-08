from urllib.parse import urlparse, urlunparse, urljoin
import re
from .config import Config

def normalize_url(base_url: str, url: str) -> str:
    """
    Normalizes a URL by resolving relative links, removing fragments,
    and stripping tracking parameters.
    """
    # Resolve relative URL
    absolute_url = urljoin(base_url, url)
    
    parsed = urlparse(absolute_url)
    
    # Force HTTPS (assuming target site is HTTPS)
    scheme = "https" if parsed.scheme in ["http", "https", ""] else parsed.scheme
    
    # Remove fragments (#)
    fragment = ""
    
    # Strip obvious tracking params (e.g. utm_)
    query_parts = parsed.query.split('&') if parsed.query else []
    clean_query = []
    for part in query_parts:
        lower_part = part.lower()
        if part and not lower_part.startswith('utm_') and not lower_part.startswith('gclid'):
            clean_query.append(part)
    query = "&".join(clean_query)
    
    # Reconstruct
    normalized = urlunparse((scheme, parsed.netloc, parsed.path, parsed.params, query, fragment))
    
    # Ensure no trailing slash if path ends with it, to normalize e.g. /page and /page/
    if normalized.endswith('/') and len(normalized) > max(len(scheme) + 3 + len(parsed.netloc), 0):
        # We don't remove trailing slash from domain root (https://www.sumasoft.com/)
        if parsed.path != '/':
            normalized = normalized[:-1]
            
    return normalized

def is_valid_url(url: str) -> bool:
    """
    Checks if a URL should be crawled based on domain and exclusion patterns.
    """
    parsed = urlparse(url)

    if parsed.scheme.lower() not in {"http", "https"}:
        return False
    if any(value in url for value in ('"', "'", "<", ">", "\\")):
        return False
    if re.search(r"%(?:22|27|3c|3e|5c)", url, re.I) or re.search(r"\s", url):
        return False
    
    # Must belong to allowed domain
    if parsed.netloc.lower() != Config.ALLOWED_DOMAIN.lower():
        return False

    normalized_path = parsed.path.rstrip('/') or '/'
    if normalized_path in Config.EXCLUDED_EXACT_PATHS:
        return False
        
    # Check exclusion patterns
    lower_url = url.lower()
    for pattern in Config.EXCLUDED_PATTERNS:
        if pattern.lower() in lower_url:
            return False
            
    # Check for static file extensions to ignore
    ignored_extensions = [
        '.pdf', '.jpg', '.jpeg', '.png', '.gif', '.webp', '.svg', '.ico',
        '.zip', '.doc', '.docx', '.xls', '.xlsx', '.mp4', '.mp3', '.css', '.js',
    ]
    if any(parsed.path.lower().endswith(ext) for ext in ignored_extensions):
        return False
        
    return True

def get_category_from_url(url: str):
    """
    Attempts to guess category based on URL structure.
    Returns (category, subcategory)
    """
    parsed = urlparse(url)
    path_parts = [p for p in parsed.path.split('/') if p]
    
    category = None
    subcategory = None
    
    if len(path_parts) >= 1:
        category_slug = path_parts[0]
        # Format slug to Title Case
        category = category_slug.replace('-', ' ').title()
        
    if len(path_parts) >= 2:
        subcat_slug = path_parts[1]
        subcategory = subcat_slug.replace('-', ' ').title()
        
    return category, subcategory
