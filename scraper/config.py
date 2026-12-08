import os

class Config:
    # Target Configuration
    BASE_URL = "https://www.sumasoft.com"
    ALLOWED_DOMAIN = "www.sumasoft.com"
    SITEMAP_URL = f"{BASE_URL}/sitemap.xml"
    SITEMAP_URLS = (
        f"{BASE_URL}/sitemap.xml",
        f"{BASE_URL}/sitemap_index.xml",
    )

    # Request Configuration
    USER_AGENT = "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/120.0.0.0 Safari/537.36"
    REQUEST_TIMEOUT = 15  # seconds
    REQUEST_DELAY = 1.0   # seconds between requests to avoid rate limits
    MAX_RETRIES = 3

    # Selenium Configuration
    SELENIUM_ENABLED = True
    SELENIUM_TIMEOUT = 20  # seconds

    # Storage Configuration
    BASE_DATA_DIR = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "data")
    RAW_HTML_DIR = os.path.join(BASE_DATA_DIR, "raw_html")
    STRUCTURED_DIR = os.path.join(BASE_DATA_DIR, "structured")
    MANIFEST_DIR = os.path.join(BASE_DATA_DIR, "manifests")
    MANIFEST_FILE = os.path.join(MANIFEST_DIR, "crawl_manifest.jsonl")

    @classmethod
    def configure_output_dir(cls, output_dir: str) -> None:
        """Point every crawler artifact at one immutable run directory."""
        cls.BASE_DATA_DIR = os.path.abspath(output_dir)
        cls.RAW_HTML_DIR = os.path.join(cls.BASE_DATA_DIR, "raw_html")
        cls.STRUCTURED_DIR = os.path.join(cls.BASE_DATA_DIR, "structured")
        cls.MANIFEST_DIR = os.path.join(cls.BASE_DATA_DIR, "manifests")
        cls.MANIFEST_FILE = os.path.join(cls.MANIFEST_DIR, "crawl_manifest.jsonl")
    
    # Crawler Constraints
    MAX_PAGES = 1000 # Safety limit
    
    # URL Exclusion Patterns
    EXCLUDED_PATTERNS = [
        "/wp-admin/",
        "/wp-login",
        "/wp-content/",
        "/tag/",
        "/author/",
        "/category/",
        "/portfolio-category/",
        "/portfolio-tag/",
        "/portfolios/page/",
        "/media-category/",
        "/blogs/page/",
        "/feed/",
        "/search/",
        "?replytocom=",
        "mailto:",
        "javascript:",
        "tel:"
    ]

    # Known WordPress utility/duplicate pages that must not enter the knowledge base.
    EXCLUDED_EXACT_PATHS = {
        "/application-services/title",
        "/certifications-2",
        "/contact-us-2",
        "/elementor-48056",
        "/webinar-thank-you",
        # Navigation/archive hubs with no standalone answerable content.
        "/blogs",
        "/digital",
        "/indiastack",
        "/portfolios",
        "/services",
        "/social",
        "/webinar",
        # PDF-only placeholder; ingest through a document pipeline instead.
        "/apparel-garment-industry",
    }
