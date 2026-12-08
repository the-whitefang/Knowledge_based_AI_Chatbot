"""Extract the service hierarchy from Suma Soft's primary mega-menu.

The global navigation is intentionally excluded from page-body extraction. This
module captures only the three service branches as structured relationship data
for a single authority page (the homepage).
"""

from __future__ import annotations

import re
from typing import Any, Dict, List, Optional

from bs4 import BeautifulSoup, Tag

from .config import Config
from .url_utils import is_valid_url, normalize_url


SERVICE_ROOTS = ("Application Services", "Business Services", "Digital")


def _clean_text(value: str) -> str:
    return re.sub(r"\s+", " ", value or "").strip()


def _direct_child(tag: Tag, name: str) -> Optional[Tag]:
    return tag.find(name, recursive=False)


def _node_from_li(item: Tag) -> Optional[Dict[str, Any]]:
    anchor = _direct_child(item, "a")
    if anchor is None:
        return None
    title_node = anchor.select_one(".mega-menu-title")
    title = _clean_text(title_node.get_text(" ", strip=True) if title_node else anchor.get_text(" ", strip=True))
    if not title:
        return None

    node: Dict[str, Any] = {"title": title}
    href = anchor.get("href")
    if isinstance(href, str) and href.strip():
        normalized = normalize_url(Config.BASE_URL, href.strip())
        if is_valid_url(normalized):
            node["url"] = normalized

    submenu = _direct_child(item, "ul")
    children: List[Dict[str, Any]] = []
    if submenu is not None:
        children = _nodes_from_menu(submenu)
    if children:
        node["children"] = children
    return node


def _nodes_from_menu(menu: Tag) -> List[Dict[str, Any]]:
    """Flatten layout-only row/column wrappers while preserving semantic items."""
    nodes: List[Dict[str, Any]] = []
    for item in menu.find_all("li", recursive=False):
        if _direct_child(item, "a") is not None:
            node = _node_from_li(item)
            if node:
                nodes.append(node)
            continue
        for nested_menu in item.find_all("ul", recursive=False):
            nodes.extend(_nodes_from_menu(nested_menu))
    return nodes


def extract_service_taxonomy(soup: BeautifulSoup) -> List[Dict[str, Any]]:
    """Return the three service trees in displayed menu order."""
    menu = soup.select_one("#mega-menu-primary-menu")
    if menu is None:
        return []

    wanted = {name.casefold() for name in SERVICE_ROOTS}
    roots: List[Dict[str, Any]] = []
    for item in menu.find_all("li", recursive=False):
        node = _node_from_li(item)
        if node and node["title"].casefold() in wanted:
            roots.append(node)
    return roots
