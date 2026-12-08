import unittest
from bs4 import BeautifulSoup
from scraper.cleaner import clean_html
from scraper.crawler import (
    derive_description,
    extract_sitemap_locations,
    promote_root_section,
    requires_dynamic_render,
)
from scraper.dom_extractor import extract_page_dom
from scraper.extractor import extract_images, extract_links, extract_metadata
from scraper.parser import parse_html_hierarchy
from scraper.models import Section
from scraper.url_utils import normalize_url, is_valid_url

class TestScraper(unittest.TestCase):
    def test_url_normalization(self):
        base = "https://www.sumasoft.com"
        self.assertEqual(normalize_url(base, "/about"), "https://www.sumasoft.com/about")
        self.assertEqual(normalize_url(base, "https://www.sumasoft.com/about/"), "https://www.sumasoft.com/about")
        self.assertEqual(normalize_url(base, "/page#section"), "https://www.sumasoft.com/page")
        self.assertEqual(normalize_url(base, "/page?utm_source=test&valid=1"), "https://www.sumasoft.com/page?valid=1")

    def test_valid_url(self):
        self.assertTrue(is_valid_url("https://www.sumasoft.com/application-services/custom"))
        self.assertFalse(is_valid_url("https://google.com"))
        self.assertFalse(is_valid_url("https://www.sumasoft.com/wp-admin/"))
        self.assertFalse(is_valid_url("https://www.sumasoft.com/image.jpg"))
        self.assertFalse(is_valid_url("https://www.sumasoft.com/image.webp"))
        self.assertFalse(is_valid_url("https://www.sumasoft.com/portfolio-tag/business-services"))
        self.assertFalse(is_valid_url("https://www.sumasoft.com/blogs/page/2"))
        self.assertFalse(is_valid_url("https://www.sumasoft.com/webinar-thank-you"))
        self.assertFalse(is_valid_url("https://www.sumasoft.com/services/%22"))
        self.assertFalse(is_valid_url("https://www.sumasoft.com/bad path"))
        self.assertFalse(is_valid_url("https://www.sumasoft.com/portfolios/page/4"))
        self.assertFalse(is_valid_url("https://www.sumasoft.com/media-category/example"))
        self.assertFalse(is_valid_url("https://www.sumasoft.com/services"))
        self.assertFalse(is_valid_url("https://www.sumasoft.com/apparel-garment-industry"))

    def test_html_hierarchy(self):
        html = """
        <html><body>
            <h1>Main Title</h1>
            <p>Intro text.</p>
            <h2>Section 1</h2>
            <p>Section 1 text.</p>
            <h3>Subsection 1.1</h3>
            <p>Subsection 1.1 text.</p>
            <h2>Section 2</h2>
            <p>Section 2 text.</p>
        </body></html>
        """
        soup = BeautifulSoup(html, 'lxml')
        sections = parse_html_hierarchy(soup)
        
        self.assertEqual(len(sections), 1)
        self.assertEqual(sections[0].heading, "Main Title")
        self.assertEqual(sections[0].content, "Intro text.")
        self.assertEqual(len(sections[0].subsections), 2)
        
        s1 = sections[0].subsections[0]
        self.assertEqual(s1.heading, "Section 1")
        self.assertEqual(s1.content, "Section 1 text.")
        self.assertEqual(len(s1.subsections), 1)
        
        s1_1 = s1.subsections[0]
        self.assertEqual(s1_1.heading, "Subsection 1.1")
        self.assertEqual(s1_1.content, "Subsection 1.1 text.")
        
        s2 = sections[0].subsections[1]
        self.assertEqual(s2.heading, "Section 2")
        self.assertEqual(s2.content, "Section 2 text.")
        self.assertEqual(len(s2.subsections), 0)

    def test_outer_div_does_not_flatten_nested_headings(self):
        html = """
        <html><body><div class="elementor-wrapper">
          <p>Intro before the first heading.</p>
          <section><h1>Service</h1><div><p>Overview.</p></div></section>
          <section><h2>Benefits</h2><div><p>Benefit details.</p></div></section>
        </div></body></html>
        """
        sections = parse_html_hierarchy(BeautifulSoup(html, "lxml"))

        self.assertEqual([section.heading for section in sections], ["Root", "Service"])
        self.assertEqual(sections[0].content, "Intro before the first heading.")
        self.assertEqual(sections[1].content, "Overview.")
        self.assertEqual(sections[1].subsections[0].heading, "Benefits")
        self.assertEqual(sections[1].subsections[0].content, "Benefit details.")

    def test_cleaner_isolates_page_elementor_content(self):
        html = """
        <html><body class="elementor-page elementor-page-42">
          <div class="elementor elementor-99">
            <div id="mega-menu-wrap-primary-menu">Global navigation</div>
          </div>
          <div class="elementor elementor-42">
            <h1>Real Page</h1><p>Useful content.</p>
            <section><h2>Related Blogs</h2><p>Unrelated card.</p></section>
            <div class="elementor-widget-search">Input your search keywords and press Enter.</div>
          </div>
        </body></html>
        """
        cleaned = clean_html(BeautifulSoup(html, "lxml"))
        text = cleaned.get_text(" ", strip=True)

        self.assertIn("Real Page", text)
        self.assertIn("Useful content.", text)
        self.assertNotIn("Global navigation", text)
        self.assertNotIn("Related Blogs", text)
        self.assertNotIn("Unrelated card", text)
        self.assertNotIn("search keywords", text)

    def test_semantic_main_selection_and_structural_pruning(self):
        html = """
        <html><body>
          <header><a href="/global">Global menu</a></header>
          <main><h1>Primary Page</h1><p>Authoritative content.</p>
            <div role="dialog"><p>Modal promotion</p></div>
            <form><input type="search"><button>Search</button></form>
          </main>
          <footer>Footer address</footer>
        </body></html>
        """
        extraction = extract_page_dom(BeautifulSoup(html, "lxml"), "https://www.sumasoft.com")
        text = extraction.content_soup.get_text(" ", strip=True)

        self.assertEqual(extraction.selection_strategy, "main")
        self.assertIn("Authoritative content.", text)
        self.assertNotIn("Global menu", text)
        self.assertNotIn("Modal promotion", text)
        self.assertNotIn("Search", text)
        self.assertNotIn("Footer address", text)

    def test_related_cards_become_relationships_not_body(self):
        html = """
        <html><body><main><h1>Service</h1><p>Service body.</p>
          <section><h2>Related Blogs</h2>
            <article><a href="/blogs/example"><h3>Example Blog</h3>
              <p>Useful related summary.</p></a></article>
          </section>
        </main></body></html>
        """
        extraction = extract_page_dom(BeautifulSoup(html, "lxml"), "https://www.sumasoft.com")
        text = extraction.content_soup.get_text(" ", strip=True)

        self.assertNotIn("Related Blogs", text)
        self.assertNotIn("Example Blog", text)
        self.assertEqual(len(extraction.related_content), 1)
        relation = extraction.related_content[0]
        self.assertEqual(relation.relation_type, "blog")
        self.assertEqual(relation.title, "Example Blog")
        self.assertEqual(relation.url, "https://www.sumasoft.com/blogs/example")

    def test_shared_related_section_is_segmented_by_heading(self):
        html = """
        <html><body><main><h1>Service</h1><p>Body.</p><section>
          <h2>Related Case Studies</h2>
          <a href="/case-studies/example"><h3>Example Case Study</h3></a>
          <h6>Software TestingCrafted and tested a solution.</h6>
          <h2>Related Blogs</h2>
          <a href="/blogs/example"><h3>Example Blog</h3></a>
          <a href="/category/blogs/example">Taxonomy</a>
        </section></main></body></html>
        """
        extraction = extract_page_dom(BeautifulSoup(html, "lxml"), "https://www.sumasoft.com")

        self.assertEqual(
            [(item.relation_type, item.title, item.resolution_status) for item in extraction.related_content],
            [
                ("case_study", "Example Case Study", "resolved"),
                ("case_study", "Software Testing", "unresolved_no_url"),
                ("blog", "Example Blog", "resolved"),
            ],
        )
        self.assertEqual(extraction.related_content[1].summary, "Crafted and tested a solution.")

    def test_accessible_accordion_is_preserved_as_hierarchy(self):
        html = """
        <html><body><main><h1>FAQ Page</h1>
          <div role="heading" aria-level="2">FAQs</div>
          <button aria-expanded="false" aria-controls="answer-1"><span>What is it?</span></button>
          <div id="answer-1"><p>It is the answer.</p></div>
        </main></body></html>
        """
        sections = parse_html_hierarchy(clean_html(BeautifulSoup(html, "lxml")))

        self.assertEqual(sections[0].heading, "FAQ Page")
        self.assertEqual(sections[0].subsections[0].heading, "FAQs")
        question = sections[0].subsections[0].subsections[0]
        self.assertEqual(question.heading, "What is it?")
        self.assertEqual(question.content, "It is the answer.")

    def test_content_links_exclude_global_navigation_after_cleaning(self):
        html = """
        <html><body class="elementor-page-7">
          <nav><a href="/global">Global</a></nav>
          <div class="elementor elementor-7">
            <h1>Page</h1><p><a href="/relevant">Relevant source</a></p>
          </div>
        </body></html>
        """
        cleaned = clean_html(BeautifulSoup(html, "lxml"))
        links = extract_links(cleaned, "https://www.sumasoft.com")

        self.assertEqual([(link.text, link.url) for link in links], [
            ("Relevant source", "https://www.sumasoft.com/relevant")
        ])

    def test_theme_h1_is_prepended_to_selected_page_content(self):
        html = """
        <html><body class="elementor-page-42">
          <div class="theme-hero"><h1>Authoritative Page Heading</h1></div>
          <div class="elementor elementor-42"><p>Intro.</p><h2>Details</h2></div>
        </body></html>
        """
        cleaned = clean_html(BeautifulSoup(html, "lxml"))
        sections = parse_html_hierarchy(cleaned)

        self.assertEqual(sections[0].heading, "Authoritative Page Heading")
        self.assertEqual(sections[0].content, "Intro.")
        self.assertEqual(sections[0].subsections[0].heading, "Details")

    def test_content_logo_is_retained_as_meaningful_image(self):
        html = """<html><body><main>
          <img data-src="/partners/company-logo.webp" alt=" Example Partner ">
        </main></body></html>"""
        images = extract_images(BeautifulSoup(html, "lxml"), "https://www.sumasoft.com")

        self.assertEqual(len(images), 1)
        self.assertEqual(images[0].alt, "Example Partner")
        self.assertEqual(images[0].url, "https://www.sumasoft.com/partners/company-logo.webp")

    def test_metadata_fallback_and_known_title_artifact_cleanup(self):
        html = """<html><head>
          <title>Privacy Policy - Suma Soft %</title>
          <meta property="og:description" content="  Useful   summary. ">
        </head></html>"""
        metadata = extract_metadata(BeautifulSoup(html, "lxml"))

        self.assertEqual(metadata["title"], "Privacy Policy - Suma Soft")
        self.assertEqual(metadata["meta_description"], "Useful summary.")

    def test_sitemap_parser_ignores_nested_image_locations(self):
        xml = """<?xml version="1.0" encoding="UTF-8"?>
        <urlset xmlns="http://www.sitemaps.org/schemas/sitemap/0.9"
                xmlns:image="http://www.google.com/schemas/sitemap-image/1.1">
          <url><loc>https://www.sumasoft.com/page</loc>
            <image:image><image:loc>https://www.sumasoft.com/image.webp</image:loc></image:image>
          </url>
        </urlset>"""
        pages, children = extract_sitemap_locations(xml)
        self.assertEqual(pages, ["https://www.sumasoft.com/page"])
        self.assertEqual(children, [])

    def test_sitemap_index_parser_returns_children(self):
        xml = """<?xml version="1.0" encoding="UTF-8"?>
        <sitemapindex xmlns="http://www.sitemaps.org/schemas/sitemap/0.9">
          <sitemap><loc>https://www.sumasoft.com/post-sitemap.xml</loc></sitemap>
        </sitemapindex>"""
        pages, children = extract_sitemap_locations(xml)
        self.assertEqual(pages, [])
        self.assertEqual(children, ["https://www.sumasoft.com/post-sitemap.xml"])

    def test_image_heavy_page_is_not_mistaken_for_dynamic_shell(self):
        html = '<html><body><h1>Partners</h1>' + ''.join(
            f'<img src="/{index}.webp" alt="Partner {index}">' for index in range(4)
        ) + '</body></html>'
        self.assertFalse(requires_dynamic_render(BeautifulSoup(html, "lxml")))

    def test_empty_client_rendered_shell_requires_browser(self):
        html = '<html><body><div id="app">Loading</div></body></html>'
        self.assertTrue(requires_dynamic_render(BeautifulSoup(html, "lxml")))

    def test_meaningful_root_content_uses_metadata_title_fallback(self):
        sections = [Section("Root", 0, "Substantial webinar content. " * 8)]
        promoted = promote_root_section(sections, "Revenue Webinar - Suma Soft")

        self.assertTrue(promoted)
        self.assertEqual(sections[0].heading, "Revenue Webinar")
        self.assertEqual(sections[0].level, 1)

    def test_pre_heading_text_merges_into_existing_h1(self):
        sections = [
            Section("Root", 0, "Hero eyebrow and introductory copy."),
            Section("Real H1", 1, "Main body."),
        ]
        promoted = promote_root_section(sections, "Metadata Title - Suma Soft")

        self.assertFalse(promoted)
        self.assertEqual(len(sections), 1)
        self.assertEqual(sections[0].heading, "Real H1")
        self.assertIn("Hero eyebrow", sections[0].content)

    def test_metadata_h1_wraps_content_when_dom_starts_at_h2(self):
        sections = [
            Section("Root", 0, "Event introduction."),
            Section("Event details", 2, "Details."),
        ]
        promoted = promote_root_section(sections, "Annual Event - Suma Soft")

        self.assertTrue(promoted)
        self.assertEqual(sections[0].heading, "Annual Event")
        self.assertEqual(sections[0].subsections[0].heading, "Event details")

    def test_description_is_derived_from_body_with_length_limit(self):
        sections = [Section("Page", 1, "Useful service explanation " * 30)]
        description = derive_description(sections, limit=100)

        self.assertLessEqual(len(description), 101)
        self.assertTrue(description.endswith("…"))

if __name__ == '__main__':
    unittest.main()
