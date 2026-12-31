import json
import sys
import time
from pathlib import Path
import pandas as pd
from src.rag import retrieve, build_prompt
from src.llm import ask_llm

Q_FILE = Path('data/eval/questions.csv')
CACHE = Path('cache/eval_answers.json')
RESULTS = Path('results')

def load_questions():
    return pd.read_csv(Q_FILE, dtype=str).fillna('')

def _alts(value):
    return [v.strip() for v in str(value).split(';') if v.strip()]

def is_gold(hit, row):
    sources = _alts(row['source'])
    pages = [int(p) for p in _alts(row['page'])]
    m = hit['meta']
    return m['source'] in sources and int(m['page']) in pages

def retrieval_eval(search_fn, k=5, name='vector'):
    df = load_questions()
    rows = []
    for _, r in df.iterrows():
        hits = search_fn(r['question'], k)
        rank = next((i + 1 for i, h in enumerate(hits) if is_gold(h, r)), None)
        rows.append({'id': r['id'], 'type': r['type'], 'hit': rank is not None,
                     'rr': 1 / rank if rank else 0.0})
    out = pd.DataFrame(rows)
    summary = out.groupby('type')[['hit', 'rr']].mean().round(3)
    summary.loc['ALL'] = out[['hit', 'rr']].mean().round(3)
    summary.columns = ['recall@' + str(k), 'MRR']
    RESULTS.mkdir(exist_ok=True)
    out.to_csv(RESULTS / ('retrieval_' + name + '_k' + str(k) + '.csv'), index=False)
    return summary

def _load_cache():
    return json.loads(CACHE.read_text(encoding='utf-8')) if CACHE.exists() else {}

def _save_cache(c):
    CACHE.parent.mkdir(exist_ok=True)
    CACHE.write_text(json.dumps(c, ensure_ascii=False, indent=1), encoding='utf-8')

def _llm(prompt):
    for attempt in range(3):
        try:
            return ask_llm(prompt)
        except Exception as e:
            print('  retry', attempt + 1, ':', e)
            time.sleep(10 * (attempt + 1))
    return None

def judge_prompt(question, expected, got):
    return ('Question: ' + question + '\nExpected answer: ' + expected +
            '\nSystem answer: ' + got +
            '\nDoes the system answer give the same key fact as the expected answer? '
            'Ignore extra detail and wording differences. Reply with only YES or NO.')

def answer_eval(search_fn, k=5, name='vector', limit=None):
    df = load_questions()
    if limit:
        df = df.head(limit)
    cache = _load_cache()
    rows = []
    for _, r in df.iterrows():
        key = name + '|' + str(k) + '|' + r['id']
        if key not in cache:
            hits = search_fn(r['question'], k)
            ans = _llm(build_prompt(r['question'], hits))
            if ans is None:
                continue
            verdict = _llm(judge_prompt(r['question'], r['expected_answer'], ans))
            if verdict is None:
                continue
            cache[key] = {'answer': ans,
                          'correct': verdict.strip().upper().startswith('YES'),
                          'retrieved': any(is_gold(h, r) for h in hits)}
            _save_cache(cache)
            print('  done question', r['id'])
            time.sleep(4)
        rows.append({'id': r['id'], 'type': r['type'],
                     'question': r['question'], 'expected': r['expected_answer'],
                     **cache[key]})
    out = pd.DataFrame(rows)
    RESULTS.mkdir(exist_ok=True)
    out.to_csv(RESULTS / ('answers_' + name + '_k' + str(k) + '.csv'),
               index=False, encoding='utf-8-sig')
    summary = out.groupby('type')[['retrieved', 'correct']].mean().round(3)
    summary.loc['ALL'] = out[['retrieved', 'correct']].mean().round(3)
    return summary

if __name__ == '__main__':
    mode = sys.argv[1] if len(sys.argv) > 1 else 'retrieval'
    if mode == 'retrieval':
        print(retrieval_eval(retrieve, 5))
    else:
        lim = int(sys.argv[2]) if len(sys.argv) > 2 else None
        print(answer_eval(retrieve, 5, limit=lim))