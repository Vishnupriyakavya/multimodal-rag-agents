import pandas as pd
from src.ingest import col
from src.rag import retrieve

print('Chunks in database:', col.count())
print('Stored source names:', sorted({m['source'] for m in col.get()['metadatas']}))

df = pd.read_csv('data/eval/questions.csv', dtype=str).fillna('')
print('Questions:', len(df))
for _, r in df.head(3).iterrows():
    print()
    print('Q:', r['question'])
    print('Gold  :', repr(r['source']), 'page', repr(r['page']))
    for h in retrieve(r['question'], 5):
        print('  got :', repr(h['meta']['source']), 'page', h['meta']['page'], h['meta']['type'])