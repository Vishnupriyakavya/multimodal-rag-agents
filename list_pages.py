from collections import defaultdict
from src.ingest import col

r = col.get()
pages = defaultdict(set)
for m in r['metadatas']:
    pages[(m['source'], m['page'])].add(m['type'])

for (src, pg) in sorted(pages):
    print(src, '| page', pg, '|', ', '.join(sorted(pages[(src, pg)])))