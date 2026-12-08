import requests
import time
import logging
from typing import Tuple, Optional
from .config import Config

logger = logging.getLogger(__name__)

class Downloader:
    def __init__(self):
        self.session = requests.Session()
        self.session.headers.update({
            'User-Agent': Config.USER_AGENT,
            'Accept': 'text/html,application/xhtml+xml,application/xml;q=0.9,image/avif,image/webp,*/*;q=0.8',
            'Accept-Language': 'en-US,en;q=0.5'
        })
        self.last_request_time = 0

    def fetch(self, url: str) -> Tuple[Optional[str], int, Optional[str]]:
        """
        Fetches a URL using requests.
        Returns (html_content, http_status_code, error_message)
        """
        # Rate limiting
        elapsed = time.time() - self.last_request_time
        if elapsed < Config.REQUEST_DELAY:
            time.sleep(Config.REQUEST_DELAY - elapsed)
            
        retries = 0
        while retries <= Config.MAX_RETRIES:
            try:
                logger.debug(f"Fetching {url} (Attempt {retries + 1})")
                response = self.session.get(url, timeout=Config.REQUEST_TIMEOUT)
                self.last_request_time = time.time()
                
                # Check if it's HTML content
                content_type = response.headers.get('Content-Type', '')
                if not any(t in content_type.lower() for t in ['text/html', 'text/xml', 'application/xml']) and response.status_code == 200:
                    logger.warning(f"URL {url} returned non-HTML/XML content: {content_type}")
                    return None, response.status_code, f"Non-HTML/XML content: {content_type}"
                    
                if response.status_code == 200:
                    return response.text, response.status_code, None
                elif response.status_code in [403, 404, 410]:
                    # Client errors, no point retrying
                    logger.warning(f"URL {url} returned {response.status_code}")
                    return None, response.status_code, f"HTTP {response.status_code}"
                else:
                    # Server errors, maybe retry
                    logger.warning(f"URL {url} returned {response.status_code}, retrying...")
                    retries += 1
                    time.sleep(Config.REQUEST_DELAY * (2 ** retries)) # Exponential backoff
                    
            except requests.exceptions.Timeout:
                logger.warning(f"Timeout fetching {url}")
                retries += 1
                error = "Timeout"
            except requests.exceptions.ConnectionError as e:
                logger.warning(f"Connection error fetching {url}: {e}")
                retries += 1
                error = f"Connection error: {e}"
            except Exception as e:
                logger.error(f"Unexpected error fetching {url}: {e}")
                return None, 0, str(e)
                
        return None, 0, f"Max retries exceeded. Last error: {error}"
