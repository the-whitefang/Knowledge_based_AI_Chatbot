import json
import os
import hashlib
from typing import Dict, Any
from .config import Config

def _get_filename_from_url(url: str) -> str:
    """Generates a safe filename based on the URL hash."""
    return hashlib.md5(url.encode('utf-8')).hexdigest()

def save_raw_html(url: str, html: str, fetch_method: str):
    """Saves raw HTML to disk."""
    method_dir = os.path.join(Config.RAW_HTML_DIR, fetch_method)
    os.makedirs(method_dir, exist_ok=True)
    
    filename = f"{_get_filename_from_url(url)}.html"
    filepath = os.path.join(method_dir, filename)
    
    with open(filepath, 'w', encoding='utf-8') as f:
        f.write(html)

def save_structured_data(url: str, data: Dict[str, Any]):
    """Saves parsed structured data as JSON."""
    os.makedirs(Config.STRUCTURED_DIR, exist_ok=True)
    
    filename = f"{_get_filename_from_url(url)}.json"
    filepath = os.path.join(Config.STRUCTURED_DIR, filename)
    
    with open(filepath, 'w', encoding='utf-8') as f:
        json.dump(data, f, indent=2, ensure_ascii=False)

def append_to_manifest(entry: Dict[str, Any]):
    """Appends a single line JSON entry to the crawl manifest."""
    os.makedirs(Config.MANIFEST_DIR, exist_ok=True)
    
    with open(Config.MANIFEST_FILE, 'a', encoding='utf-8') as f:
        f.write(json.dumps(entry) + '\n')
