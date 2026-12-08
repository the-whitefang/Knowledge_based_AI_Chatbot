"""Semantic DOM isolation for Suma Soft page content and relationships."""

import re
from dataclasses import dataclass, field
from typing import List, Optional, Tuple

from bs4 import BeautifulSoup, Tag

from .models import RelatedContent
from .url_utils import is_valid_url, normalize_url


_GLOBAL_TAGS = {
    "header", "footer", "nav", "aside", "form", "dialog", "iframe",
    "script", "style", "noscript", "template", "svg", "canvas",
}
_GLOBAL_ROLES = {"banner", "contentinfo", "navigation", "search", "dialog"}
_GLOBAL_TOKEN = re.compile(
    r"(?:^|[-_])(?:mega|menu|navbar|breadcrumb|modal|popup|cookie|consent|"
    r"share|shared|social|search|sidebar)(?:[-_]|$)",
    re.I,
)
_RELATED_HEADING = re.compile(
    r"^related\s+(?P<kind>blogs?|case studies|posts?|articles?)$", re.I
)
_CTA_HEADING = re.compile(
    r"^(?:let['’]?s\s+connect!?|here\s+to\s+help\s+your\s+every\s+business\s+need)$",
    re.I,
)
_SEARCH_MARKER = re.compile(r"input your search keywords and press enter", re.I)


@dataclass
class DOMExtraction:
    content_soup: BeautifulSoup
    related_content: List[RelatedContent] = field(default_factory=list)
    selection_strategy: str = "body_fallback"


def _text(node: Tag) -> str:
    return re.sub(r"\s+", " ", node.get_text(" ", strip=True)).strip()


def _identity_tokens(node: Tag) -> str:
    values = [str(node.get("id") or ""), *(str(value) for value in node.get("class") or [])]
    return " ".join(values)


def _is_global_component(node: Tag) -> bool:
    if node.name in {"html", "body"}:
        return False
    if node.name in _GLOBAL_TAGS:
        return True
    if str(node.get("role") or "").casefold() in _GLOBAL_ROLES:
        return True
    if str(node.get("aria-modal") or "").casefold() == "true":
        return True
    return bool(_GLOBAL_TOKEN.search(_identity_tokens(node)))


def _elementor_page_candidate(soup: BeautifulSoup) -> Optional[Tag]:
    body = soup.body
    if body is None:
        return None
    for class_name in body.get("class") or []:
        match = re.fullmatch(r"elementor-page-(\d+)", str(class_name))
        if match:
            candidate = soup.select_one(f".elementor-{match.group(1)}")
            if candidate is not None:
                return candidate
    return None


def _candidate_score(node: Tag, strategy: str) -> int:
    text_length = len(_text(node))
    headings = len(node.find_all(["h1", "h2", "h3", "h4", "h5", "h6"]))
    paragraphs = len(node.find_all(["p", "li", "blockquote", "table"]))
    links = len(node.find_all("a"))
    boost = {
        "main": 120_000,
        "article": 100_000,
        "role_main": 110_000,
        "page_elementor": 115_000,
        "elementor_document": 90_000,
        "content_fallback": 60_000,
    }.get(strategy, 0)
    return boost + text_length + headings * 250 + paragraphs * 40 - links * 8


def locate_primary_content(soup: BeautifulSoup) -> Tuple[Tag, str]:
    """Choose the best semantic or page-template-specific content container."""
    body = soup.body or soup
    candidates: List[Tuple[Tag, str]] = []
    candidates.extend((node, "main") for node in soup.find_all("main"))
    candidates.extend((node, "article") for node in soup.find_all("article"))
    candidates.extend((node, "role_main") for node in soup.find_all(attrs={"role": "main"}))
    page_elementor = _elementor_page_candidate(soup)
    if page_elementor is not None:
        candidates.append((page_elementor, "page_elementor"))
    candidates.extend(
        (node, "elementor_document")
        for node in soup.find_all(attrs={"data-elementor-type": re.compile(r"^(?:wp-page|single-post|wp-post)$")})
    )
    candidates.extend(
        (node, "content_fallback")
        for node in soup.find_all(
            class_=re.compile(r"(?:^|[-_])(?:entry|post|page)[-_]content(?:$|[-_])", re.I)
        )
    )
    candidates = [item for item in candidates if not _is_global_component(item[0]) and _text(item[0])]
    if not candidates:
        return body, "body_fallback"
    return max(candidates, key=lambda item: _candidate_score(*item))


def _bounded_scope(marker: Tag, root: Tag) -> Tag:
    """Find a removable component boundary without selecting the whole page."""
    fallback = marker
    for parent in marker.parents:
        if not isinstance(parent, Tag) or parent is root:
            break
        fallback = parent
        if parent.name in {"section", "article", "aside"}:
            return parent
        identity = _identity_tokens(parent).casefold()
        if "elementor-element" in identity and parent.find_all("a"):
            fallback = parent
    return fallback


def _relation_type(heading: str) -> str:
    lowered = heading.casefold()
    if "case stud" in lowered:
        return "case_study"
    if "blog" in lowered:
        return "blog"
    if "article" in lowered:
        return "article"
    return "post"


def _split_unlinked_label(value: str) -> Tuple[str, Optional[str]]:
    """Split a builder-concatenated label at a clear camel-case boundary."""
    boundary = re.search(r"(?<=[a-z])(?=[A-Z])", value)
    if boundary and boundary.start() >= 5:
        return value[:boundary.start()].strip(), value[boundary.start():].strip() or None
    return value.strip(), None


def _relation_segment(heading: Tag, scope: Tag) -> List[Tag]:
    """Return elements after one related heading, stopping at the next such heading."""
    descendants = list(scope.descendants)
    try:
        start = descendants.index(heading) + 1
    except ValueError:
        return []
    segment: List[Tag] = []
    for node in descendants[start:]:
        if not isinstance(node, Tag):
            continue
        if node.name and re.fullmatch(r"h[1-6]", node.name):
            if _RELATED_HEADING.fullmatch(_text(node)):
                break
        segment.append(node)
    return segment


def _extract_related(root: Tag, base_url: str) -> Tuple[List[RelatedContent], List[Tag]]:
    relationships: List[RelatedContent] = []
    scopes: List[Tag] = []
    seen = set()
    for heading in root.find_all(re.compile(r"^h[1-6]$")):
        heading_text = _text(heading)
        if not _RELATED_HEADING.fullmatch(heading_text):
            continue
        scope = _bounded_scope(heading, root)
        if scope not in scopes:
            scopes.append(scope)
        relation_type = _relation_type(heading_text)
        segment = _relation_segment(heading, scope)
        for anchor in (
            node for node in segment
            if node.name == "a" and node.has_attr("href")
        ):
            url = normalize_url(base_url, anchor["href"])
            if not url or not is_valid_url(url) or url in seen:
                continue
            title_node = anchor.find(re.compile(r"^h[1-6]$"))
            title = _text(title_node or anchor)
            if not title or title.casefold() in {"read more", "learn more", "view more"}:
                continue
            title = title[:300]
            card = anchor.find_parent(["article", "li"]) or anchor
            summary_node = card.find("p")
            summary = _text(summary_node)[:1000] if summary_node is not None else None
            relationships.append(RelatedContent(relation_type, title, url, summary))
            seen.add(url)
        for label in (
            node for node in segment
            if node.name
            and re.fullmatch(r"h[3-6]", node.name)
            and node.find("a") is None
            and node.find_parent("a") is None
        ):
            title, summary = _split_unlinked_label(_text(label))
            fingerprint = (relation_type, title.casefold())
            if not title or fingerprint in seen:
                continue
            relationships.append(
                RelatedContent(
                    relation_type=relation_type,
                    title=title[:1000],
                    url=None,
                    summary=summary,
                    resolution_status="unresolved_no_url",
                )
            )
            seen.add(fingerprint)
    return relationships, scopes


def _prune_content(root: Tag, related_scopes: List[Tag]) -> None:
    for scope in related_scopes:
        if scope.parent is not None:
            scope.decompose()

    for node in list(root.find_all(True)):
        if node.parent is None:
            continue
        if _is_global_component(node):
            node.decompose()

    for heading in list(root.find_all(re.compile(r"^h[1-6]$"))):
        if heading.parent is None:
            continue
        if _CTA_HEADING.fullmatch(_text(heading)):
            scope = _bounded_scope(heading, root)
            if scope.parent is not None:
                scope.decompose()

    for text_node in list(root.find_all(string=_SEARCH_MARKER)):
        parent = text_node.parent
        if isinstance(parent, Tag) and parent.parent is not None:
            parent.decompose()


def extract_page_dom(soup: BeautifulSoup, base_url: str) -> DOMExtraction:
    """Isolate primary content and extract non-body page relationships."""
    source = BeautifulSoup(str(soup), "lxml")
    selected, strategy = locate_primary_content(source)
    primary_h1 = next(
        (
            heading for heading in source.find_all("h1")
            if not any(
                parent.name in _GLOBAL_TAGS
                or str(parent.get("role") or "").casefold() in _GLOBAL_ROLES
                or str(parent.get("aria-modal") or "").casefold() == "true"
                for parent in heading.parents
                if isinstance(parent, Tag) and parent.name not in {"html", "body"}
            )
        ),
        None,
    )

    fragment = BeautifulSoup(f"<html><body>{str(selected)}</body></html>", "lxml")
    root = fragment.body
    relationships, related_scopes = _extract_related(root, base_url)
    _prune_content(root, related_scopes)

    if root.find("h1") is None and primary_h1 is not None:
        cloned_h1 = BeautifulSoup(str(primary_h1), "lxml").find("h1")
        if cloned_h1 is not None:
            root.insert(0, cloned_h1)

    return DOMExtraction(fragment, relationships, strategy)
