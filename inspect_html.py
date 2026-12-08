import json
from bs4 import BeautifulSoup
import sys

def analyze_html(filepath):
    with open(filepath, 'r', encoding='utf-8') as f:
        html = f.read()

    soup = BeautifulSoup(html, 'html.parser')
    
    print(f"Title: {soup.title.string if soup.title else 'N/A'}")
    
    meta_desc = soup.find('meta', attrs={'name': 'description'})
    print(f"Meta Description: {meta_desc['content'] if meta_desc else 'N/A'}")
    
    # Check for json-ld
    json_lds = soup.find_all('script', type='application/ld+json')
    print(f"JSON-LD Scripts Found: {len(json_lds)}")
    
    # Analyze headings
    for i in range(1, 7):
        tags = soup.find_all(f'h{i}')
        if tags:
            print(f"H{i} Tags: {len(tags)}")
            for tag in tags[:3]: # print first 3 as sample
                print(f"  - {tag.get_text(strip=True)[:50]}")
                
    # Main content containers?
    main = soup.find('main')
    if main:
        print("Found <main> tag")
    else:
        print("No <main> tag found")
        
    article = soup.find('article')
    if article:
        print("Found <article> tag")
        
    print("Top level div classes with most text:")
    divs = soup.find_all('div', recursive=False)
    if not divs and soup.body:
        divs = soup.body.find_all('div', recursive=False)
        
    for div in divs[:5]:
        cls = div.get('class', [])
        print(f"Div classes: {cls}, Text len: {len(div.get_text(strip=True))}")

if __name__ == '__main__':
    analyze_html(sys.argv[1])
