"""Import public Wikipedia articles as GraphRAG Markdown input documents."""

from __future__ import annotations

import argparse
import json
import re
from datetime import date
from pathlib import Path
from urllib.parse import quote

import requests

ROOT = Path(__file__).resolve().parent
INPUT_DIR = ROOT / "input"
MANIFEST = ROOT / "articles.json"
LICENSE = "Creative Commons Attribution-ShareAlike 4.0 International (CC BY-SA 4.0)"
LICENSE_URL = "https://creativecommons.org/licenses/by-sa/4.0/"
DEFAULT_TITLES = [
    "Mars Exploration Program",
    "Spirit (rover)",
    "Opportunity (rover)",
    "Curiosity (rover)",
    "Perseverance (rover)",
]


def slug(title: str) -> str:
    value = re.sub(r"[^a-z0-9]+", "_", title.lower()).strip("_")
    return value or "article"


def fetch_articles(titles: list[str]) -> list[dict[str, str]]:
    """Fetch plain text and canonical URLs through the public MediaWiki API."""
    response = requests.get(
        "https://en.wikipedia.org/w/api.php",
        params={
            "action": "query",
            "format": "json",
            "formatversion": 2,
            "prop": "extracts|info",
            "explaintext": 1,
            "inprop": "url",
            "titles": "|".join(titles),
        },
        headers={"User-Agent": "LocalWikipediaGraphRAGPrototype/1.0 (educational use)"},
        timeout=30,
    )
    response.raise_for_status()
    pages = response.json()["query"]["pages"]
    retrieved = date.today().isoformat()
    articles = []
    for page in pages:
        if page.get("missing") or not page.get("extract", "").strip():
            raise ValueError(f"Wikipedia returned no article text for: {page.get('title', '?')}")
        url = page.get("canonicalurl") or "https://en.wikipedia.org/wiki/" + quote(page["title"].replace(" ", "_"))
        articles.append({
            "title": page["title"],
            "source_url": url,
            "retrieved_at": retrieved,
            "license": LICENSE,
            "license_url": LICENSE_URL,
            "attribution": f"Wikipedia contributors; see {url}?action=history for authorship",
            "text": page["extract"].strip(),
        })
    return articles


def load_articles(path: Path) -> list[dict[str, str]]:
    raw = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(raw, list) or not raw:
        raise ValueError("The article JSON must contain a non-empty list.")
    required = {"title", "source_url", "retrieved_at", "license", "license_url", "attribution", "text"}
    for position, article in enumerate(raw, start=1):
        missing = required - article.keys()
        if missing:
            raise ValueError(f"Article {position} is missing fields: {', '.join(sorted(missing))}")
        if not article["text"].strip():
            raise ValueError(f"Article {position} has no text.")
    return raw


def write_articles(articles: list[dict[str, str]]) -> None:
    INPUT_DIR.mkdir(parents=True, exist_ok=True)
    (ROOT / "articles.json").write_text(json.dumps(articles, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    for article in articles:
        # Keep provenance alongside the text so it remains visible in the indexed source.
        content = (
            f"# {article['title']}\n\n"
            f"Source: {article['source_url']}\n"
            f"Retrieved: {article['retrieved_at']}\n"
            f"License: {article['license']} ({article['license_url']})\n"
            f"Attribution: {article['attribution']}\n\n"
            f"## Article text\n\n{article['text'].strip()}\n"
        )
        (INPUT_DIR / f"{slug(article['title'])}.md").write_text(content, encoding="utf-8")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument("--fetch", action="store_true", help="Fetch the default five Mars mission pages via Wikipedia API")
    source.add_argument("--json", type=Path, help="Import articles from a JSON file with the documented metadata fields")
    args = parser.parse_args()
    articles = fetch_articles(DEFAULT_TITLES) if args.fetch else load_articles(args.json)
    write_articles(articles)
    print(f"Imported {len(articles)} article(s) into {INPUT_DIR}")
    print(f"Metadata manifest: {ROOT / 'articles.json'}")


if __name__ == "__main__":
    main()
