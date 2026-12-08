"""Backward-compatible entry point for semantic DOM content isolation."""

from bs4 import BeautifulSoup

from .config import Config
from .dom_extractor import extract_page_dom


def clean_html(soup: BeautifulSoup) -> BeautifulSoup:
    """Return primary page content after semantic and structural pruning."""
    return extract_page_dom(soup, Config.BASE_URL).content_soup
