import sys
from pathlib import Path
import pymupdf

term = ' '.join(sys.argv[1:]).lower()
for pdf in sorted(Path('data/raw').glob('*.pdf')):
    doc = pymupdf.open(pdf)
    for i, page in enumerate(doc, start=1):
        if term in page.get_text().lower():
            print(pdf.name, '| page', i)