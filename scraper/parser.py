"""Structure-preserving HTML parsing for chatbot-ready page content."""

import re
from typing import List

from bs4 import BeautifulSoup, Tag

from .models import Section


_HEADING_RE = re.compile(r"^h([1-6])$")
_TEXT_TAGS = {"p", "li", "blockquote", "figcaption", "pre", "dt", "dd", "address"}
_ACCORDION_IDENTITY = re.compile(
    r"(?:accordion|faq).*(?:title|question)|(?:title|question).*(?:accordion|faq)",
    re.I,
)


def _normalized_text(element: Tag) -> str:
    """Return readable, whitespace-normalized text for one content element."""
    return re.sub(r"[ \t\r\f\v]+", " ", element.get_text(" ", strip=True)).strip()


def _synthetic_heading_level(element: Tag, parent_level: int) -> int:
    """Infer headings from accessible accordion/FAQ semantics."""
    if str(element.get("role") or "").casefold() == "heading":
        try:
            return min(6, max(1, int(element.get("aria-level") or parent_level + 1)))
        except (TypeError, ValueError):
            return min(6, max(2, parent_level + 1))
    if element.name == "summary":
        return min(6, max(2, parent_level + 1))
    if element.has_attr("aria-controls") or element.has_attr("aria-expanded"):
        return min(6, max(2, parent_level + 1))
    identity = " ".join(
        [str(element.get("id") or ""), *(str(value) for value in element.get("class") or [])]
    )
    if _ACCORDION_IDENTITY.search(identity):
        return min(6, max(2, parent_level + 1))
    return 0


def _is_leaf_text_container(element: Tag) -> bool:
    """Capture direct-text containers without swallowing nested headings/blocks."""
    if element.name not in {"div", "span"}:
        return False
    if element.find_parent(["h1", "h2", "h3", "h4", "h5", "h6", *_TEXT_TAGS]):
        return False
    if any(
        _synthetic_heading_level(parent, 1)
        for parent in element.parents
        if isinstance(parent, Tag) and parent.name not in {"html", "body"}
    ):
        return False
    if element.find(["h1", "h2", "h3", "h4", "h5", "h6", *_TEXT_TAGS, "table"]):
        return False
    return bool(_normalized_text(element))


def parse_html_hierarchy(soup: BeautifulSoup) -> List[Section]:
    """Group page content beneath H1-H6 headings in document order.

    Parent layout containers are deliberately never consumed as text blocks. The
    previous implementation processed a broad outer ``div`` first and then skipped
    every nested heading because that parent was marked as processed. This parser
    processes semantic leaf blocks instead, so Elementor wrappers cannot flatten an
    entire page into a single ``Root`` section.
    """
    root = soup.body or soup
    sections: List[Section] = []
    current_path: List[Section] = []
    last_content = ""
    seen_content = set()

    def add_content(content: str) -> None:
        nonlocal last_content
        content = content.strip()
        fingerprint = re.sub(r"\s+", " ", content).casefold()
        if not content or content == last_content or fingerprint in seen_content:
            return
        if not current_path:
            root_section = Section(heading="Root", level=0, content="")
            sections.append(root_section)
            current_path.append(root_section)
        current = current_path[-1]
        current.content = f"{current.content}\n\n{content}".strip()
        last_content = content
        seen_content.add(fingerprint)

    def add_section(heading: str, level: int) -> None:
        nonlocal last_content
        heading = heading.strip()
        if not heading:
            return
        # Text before the first real heading belongs to a standalone Root
        # section; it must not become the parent of the page's H1 tree.
        if current_path and current_path[-1].level == 0:
            current_path.pop()
        while current_path and current_path[-1].level >= level:
            current_path.pop()
        section = Section(heading=heading, level=level, content="")
        if current_path:
            current_path[-1].subsections.append(section)
        else:
            sections.append(section)
        current_path.append(section)
        last_content = ""

    for element in root.find_all(True):
        if not isinstance(element, Tag):
            continue

        heading_match = _HEADING_RE.match(element.name or "")
        if heading_match:
            add_section(_normalized_text(element), int(heading_match.group(1)))
            continue

        parent_level = current_path[-1].level if current_path else 1
        synthetic_level = _synthetic_heading_level(element, parent_level)
        if synthetic_level:
            if any(
                _synthetic_heading_level(parent, parent_level)
                for parent in element.parents
                if isinstance(parent, Tag) and parent.name not in {"html", "body"}
            ):
                continue
            add_section(_normalized_text(element), synthetic_level)
            continue

        if element.name == "table":
            rows = []
            for row in element.find_all("tr"):
                cells = [
                    _normalized_text(cell)
                    for cell in row.find_all(["td", "th"], recursive=False)
                ]
                if any(cells):
                    rows.append(" | ".join(cells))
            if rows:
                add_content("\n".join(rows))
            continue

        if element.find_parent("table") is not None:
            continue

        if element.name in _TEXT_TAGS:
            # Prefer the outer semantic block (for example ``li`` around ``p``)
            # so the same visible sentence is not emitted twice.
            if element.find_parent(list(_TEXT_TAGS)) is not None:
                continue
            add_content(_normalized_text(element))
            continue

        if _is_leaf_text_container(element):
            add_content(_normalized_text(element))

    return sections


def extract_tables(soup: BeautifulSoup) -> List[List[List[str]]]:
    """Extract HTML tables as rows and cells."""
    extracted_tables = []
    for table in soup.find_all("table"):
        rows = []
        for row in table.find_all("tr"):
            cells = [
                _normalized_text(cell)
                for cell in row.find_all(["td", "th"], recursive=False)
            ]
            if any(cells):
                rows.append(cells)
        if rows:
            extracted_tables.append(rows)
    return extracted_tables
