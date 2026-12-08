import logging
import time
from typing import Tuple, Optional
from selenium import webdriver
from selenium.webdriver.chrome.options import Options
from selenium.webdriver.support.ui import WebDriverWait
from selenium.webdriver.support import expected_conditions as EC
from selenium.webdriver.common.by import By
from selenium.common.exceptions import TimeoutException, WebDriverException
from .config import Config

logger = logging.getLogger(__name__)

class SeleniumFetcher:
    def __init__(self):
        self.driver = None
        self.initialized = False

    def _init_driver(self):
        if not self.initialized:
            logger.info("Initializing Selenium WebDriver...")
            chrome_options = Options()
            chrome_options.add_argument("--headless")
            chrome_options.add_argument("--disable-gpu")
            chrome_options.add_argument("--no-sandbox")
            chrome_options.add_argument("--disable-dev-shm-usage")
            chrome_options.add_argument(f"user-agent={Config.USER_AGENT}")
            
            try:
                self.driver = webdriver.Chrome(options=chrome_options)
                self.driver.set_page_load_timeout(Config.SELENIUM_TIMEOUT)
                self.initialized = True
            except Exception as e:
                logger.error(f"Failed to initialize Selenium: {e}")
                self.initialized = False

    def fetch(self, url: str) -> Tuple[Optional[str], Optional[str]]:
        """
        Fetches URL using Selenium. Returns (html_source, error_message)
        """
        if not Config.SELENIUM_ENABLED:
            return None, "Selenium is disabled in config"
            
        self._init_driver()
        
        if not self.driver:
            return None, "WebDriver not initialized"
            
        try:
            logger.info(f"Selenium fetching: {url}")
            self.driver.get(url)
            
            # Wait for body to be present
            WebDriverWait(self.driver, 10).until(
                EC.presence_of_element_located((By.TAG_NAME, "body"))
            )
            
            # Additional wait to allow dynamic content (JS) to load
            # This can be made smarter by waiting for specific elements if known
            time.sleep(3) 
            
            # Scroll to bottom to trigger lazy loading if any
            self.driver.execute_script("window.scrollTo(0, document.body.scrollHeight);")
            time.sleep(1)
            
            html = self.driver.page_source
            return html, None
            
        except TimeoutException:
            logger.warning(f"Selenium timeout on {url}")
            return None, "Selenium Timeout"
        except WebDriverException as e:
            logger.error(f"WebDriver error on {url}: {e}")
            return None, str(e)
        except Exception as e:
            logger.error(f"Unexpected Selenium error on {url}: {e}")
            return None, str(e)

    def close(self):
        if self.driver:
            self.driver.quit()
            self.initialized = False
