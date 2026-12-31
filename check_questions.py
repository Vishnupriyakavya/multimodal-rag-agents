from pathlib import Path
import pandas as pd
import pymupdf

df = pd.read_csv('data/eval/questions.csv', dtype=str).fillna('')
need = ['id', 'question', 'expected_answer', 'type', 'source', 'page', 'language']
missing = [c for c in need if c not in df.columns]
if missing:
    raise SystemExit('Missing columns: ' + str(missing))

problems = []
pages_cache = {}
for _, r in df.iterrows():
    if r['type'] not in ('text', 'table', 'scan', 'chart'):
        problems.append((r['id'], 'bad type: ' + r['type']))
    for s in [x.strip() for x in r['source'].split(';') if x.strip()]:
        p = Path('data/raw') / s
        if not p.exists():
            problems.append((r['id'], 'file not found: ' + s))
            continue
        if s not in pages_cache:
            pages_cache[s] = len(pymupdf.open(p))
        for pg in [x.strip() for x in r['page'].split(';') if x.strip()]:
            if not pg.isdigit() or not 1 <= int(pg) <= pages_cache[s]:
                problems.append((r['id'], 'bad page ' + pg + ' for ' + s))
    if not r['question'].strip() or not r['expected_answer'].strip():
        problems.append((r['id'], 'empty question or answer'))

print('Questions:', len(df))
print(df['type'].value_counts().to_string())
print()
print(df['source'].value_counts().to_string())
print('Duplicate questions:', int(df['question'].duplicated().sum()))
print('Problems:', len(problems))
for p in problems:
    print(' ', p)