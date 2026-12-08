import sys
from bs4 import BeautifulSoup
from scraper.cleaner import clean_html

def test_cleaner(filepath):
    with open(filepath, 'r', encoding='utf-8') as f:
        html = f.read()
    
    soup = BeautifulSoup(html, 'lxml')
    print("Length before:", len(str(soup)))
    clean_soup = clean_html(soup)
    print("Length after:", len(str(clean_soup)))
    
    text = clean_soup.get_text(separator=" ", strip=True)
    print("Text length after clean:", len(text))
    if len(text) < 500:
        print("Text after clean:")
        print(text)

if __name__ == '__main__':
    test_cleaner(sys.argv[1])
