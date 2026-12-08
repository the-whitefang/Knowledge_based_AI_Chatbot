import unittest

from bs4 import BeautifulSoup

from scraper.taxonomy import extract_service_taxonomy


class TestServiceTaxonomy(unittest.TestCase):
    def test_layout_wrappers_are_flattened_without_losing_service_children(self):
        soup = BeautifulSoup("""
        <ul id="mega-menu-primary-menu">
          <li><a>Business Services</a><ul>
            <li><a>Business Process Management</a><ul>
              <li class="mega-menu-row"><ul>
                <li class="mega-menu-column"><ul>
                  <li><a href="https://www.sumasoft.com/business-services/healthcare">Healthcare BPO</a></li>
                </ul></li>
              </ul></li>
            </ul></li>
          </ul></li>
        </ul>
        """, "lxml")
        taxonomy = extract_service_taxonomy(soup)
        self.assertEqual(taxonomy[0]["title"], "Business Services")
        bpm = taxonomy[0]["children"][0]
        self.assertEqual(bpm["title"], "Business Process Management")
        self.assertEqual(bpm["children"][0]["title"], "Healthcare BPO")


if __name__ == "__main__":
    unittest.main()
