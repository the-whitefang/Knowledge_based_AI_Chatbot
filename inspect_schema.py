import json, glob, os

files = glob.glob("/home/abhilash.venugopal/Desktop/Generic_Bot/data/canonical_resolved/pages/*.json")

fields = set()
page_fields = set()
section_fields = set()
link_fields = set()
image_fields = set()
table_fields = set()
meta_fields = set()
nav_item_fields = set()

has_tables = False
has_subcategories = False

for f in files:
    with open(f, 'r') as fp:
        d = json.load(fp)
        fields.update(d.keys())
        if 'navigation_path' in d and d['navigation_path']:
            for item in d['navigation_path']:
                nav_item_fields.update(item.keys())
        
        p = d.get('page', {})
        page_fields.update(p.keys())
        if p.get('subcategory'):
            has_subcategories = True
            
        def extract_sec(secs):
            for s in secs:
                section_fields.update(s.keys())
                extract_sec(s.get('subsections', []))
        
        extract_sec(p.get('content', {}).get('sections', []))
        
        for l in p.get('links', []):
            link_fields.update(l.keys())
            
        for i in p.get('images', []):
            image_fields.update(i.keys())
            
        if p.get('tables'):
            has_tables = True
            for t in p.get('tables', []):
                # tables are typically lists of rows or dicts? let's see type
                pass
                
        meta = p.get('structured_metadata', {})
        if meta:
            meta_fields.update(meta.keys())

print(f"Top: {fields}")
print(f"Nav Item: {nav_item_fields}")
print(f"Page: {page_fields}")
print(f"Has subcategory: {has_subcategories}")
print(f"Section: {section_fields}")
print(f"Link: {link_fields}")
print(f"Image: {image_fields}")
print(f"Has tables: {has_tables}")
print(f"Meta: {meta_fields}")
