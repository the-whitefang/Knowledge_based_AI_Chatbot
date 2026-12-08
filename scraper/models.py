from dataclasses import dataclass, field
from typing import List, Dict, Optional, Any
import datetime

@dataclass
class Link:
    text: str
    url: str

@dataclass
class Image:
    url: str
    alt: str
    title: Optional[str] = None

@dataclass
class RelatedContent:
    relation_type: str
    title: str
    url: Optional[str] = None
    summary: Optional[str] = None
    resolution_status: str = "resolved"

@dataclass
class Section:
    heading: str
    level: int
    content: str
    subsections: List['Section'] = field(default_factory=list)

@dataclass
class ScrapeMetadata:
    fetch_method: str
    http_status: int
    scraped_at: str = field(default_factory=lambda: datetime.datetime.utcnow().isoformat())
    fallback_reason: Optional[str] = None
    response_length: int = 0
    extracted_text_length: int = 0
    content_selection_strategy: Optional[str] = None
    heading_source: str = "dom"
    description_source: Optional[str] = None

@dataclass
class ScrapedPage:
    url: str
    title: Optional[str] = None
    canonical_url: Optional[str] = None
    canonical_url_source: str = "request_url"
    meta_description: Optional[str] = None
    
    category: Optional[str] = None
    subcategory: Optional[str] = None

    sections: List[Section] = field(default_factory=list)
    links: List[Link] = field(default_factory=list)
    images: List[Image] = field(default_factory=list)
    tables: List[List[List[str]]] = field(default_factory=list) # List of tables (rows -> cols)
    related_content: List[RelatedContent] = field(default_factory=list)
    
    structured_metadata: Dict[str, Any] = field(default_factory=dict)
    metadata: ScrapeMetadata = field(default_factory=lambda: ScrapeMetadata("unknown", 0))

    def to_dict(self):
        # Convert to a dict that is easy to serialize to JSON
        def serialize_section(sec: Section):
            return {
                "heading": sec.heading,
                "level": sec.level,
                "content": sec.content,
                "subsections": [serialize_section(s) for s in sec.subsections]
            }
        
        return {
            "url": self.url,
            "title": self.title,
            "canonical_url": self.canonical_url,
            "canonical_url_source": self.canonical_url_source,
            "meta_description": self.meta_description,
            "category": self.category,
            "subcategory": self.subcategory,
            "sections": [serialize_section(s) for s in self.sections],
            "links": [{"text": l.text, "url": l.url} for l in self.links],
            "images": [{"url": i.url, "alt": i.alt, "title": i.title} for i in self.images],
            "tables": self.tables,
            "relationships": {
                "related_content": [
                    {
                        "type": item.relation_type,
                        "title": item.title,
                        "url": item.url,
                        "summary": item.summary,
                        "resolution_status": item.resolution_status,
                    }
                    for item in self.related_content
                ]
            },
            "structured_metadata": self.structured_metadata,
            "metadata": {
                "fetch_method": self.metadata.fetch_method,
                "http_status": self.metadata.http_status,
                "scraped_at": self.metadata.scraped_at,
                "fallback_reason": self.metadata.fallback_reason,
                "response_length": self.metadata.response_length,
                "extracted_text_length": self.metadata.extracted_text_length,
                "content_selection_strategy": self.metadata.content_selection_strategy,
                "heading_source": self.metadata.heading_source,
                "description_source": self.metadata.description_source,
            }
        }
