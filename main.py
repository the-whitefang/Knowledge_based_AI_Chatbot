import logging
import argparse
import datetime
import json
import os
from pathlib import Path
from scraper.crawler import Crawler
from scraper.config import Config

def setup_logging():
    os.makedirs(Config.BASE_DATA_DIR, exist_ok=True)
    os.makedirs(os.path.join(Config.BASE_DATA_DIR, "logs"), exist_ok=True)
    
    logging.basicConfig(
        level=logging.INFO,
        format='%(asctime)s [%(levelname)s] %(name)s: %(message)s',
        handlers=[
            logging.FileHandler(os.path.join(Config.BASE_DATA_DIR, "logs", "scraper.log")),
            logging.StreamHandler()
        ]
    )

def main():
    parser = argparse.ArgumentParser(description="Suma Soft Web Scraper")
    parser.add_argument('--limit', type=int, default=Config.MAX_PAGES, help="Max pages to crawl")
    parser.add_argument('--test', action='store_true', help="Run representative test crawl")
    parser.add_argument(
        '--run-id',
        help="Immutable crawl run ID (default: UTC timestamp)",
    )
    parser.add_argument(
        '--output-root',
        type=Path,
        default=Path(__file__).resolve().parent / 'data' / 'crawl_runs',
        help="Parent directory for immutable crawl runs",
    )
    args = parser.parse_args()

    run_id = args.run_id or datetime.datetime.now(datetime.timezone.utc).strftime('%Y%m%dT%H%M%SZ')
    if not run_id.replace('-', '').replace('_', '').isalnum():
        parser.error("--run-id may contain only letters, numbers, hyphens, and underscores")
    run_dir = (args.output_root / run_id).resolve()
    if run_dir.exists() and any(run_dir.iterdir()):
        parser.error(f"run directory already exists and is not empty: {run_dir}")
    run_dir.mkdir(parents=True, exist_ok=True)
    Config.configure_output_dir(str(run_dir))
    setup_logging()

    crawler = Crawler()
    
    if args.test:
        # Override queue with representative pages
        representative_pages = [
            "https://www.sumasoft.com/",
            "https://www.sumasoft.com/application-services/",
            "https://www.sumasoft.com/business-services/",
            "https://www.sumasoft.com/digital-services/",
            "https://www.sumasoft.com/consulting/",
            "https://www.sumasoft.com/insights/",
            "https://www.sumasoft.com/industries/",
            "https://www.sumasoft.com/about-us/"
        ]
        crawler.queue = representative_pages
        stats = crawler.run(max_pages=len(representative_pages), discover=False)
    else:
        stats = crawler.run(max_pages=args.limit)
        
    print("\n--- Crawl Statistics ---")
    print(json.dumps(stats, indent=2))
    
    # Generate simple summary reports
    reports_dir = run_dir / "reports"
    reports_dir.mkdir(parents=True, exist_ok=True)
    with open(reports_dir / "CRAWL_STATS.json", "w", encoding="utf-8") as f:
        json.dump(stats, f, indent=2)
    with open(run_dir / "run_metadata.json", "w", encoding="utf-8") as f:
        json.dump({
            "run_id": run_id,
            "created_at": datetime.datetime.now(datetime.timezone.utc).isoformat(),
            "base_url": Config.BASE_URL,
            "mode": "test" if args.test else "full",
            "limit": len(representative_pages) if args.test else args.limit,
            "stats": stats,
        }, f, indent=2)
    print(f"Run artifacts: {run_dir}")

if __name__ == "__main__":
    main()
