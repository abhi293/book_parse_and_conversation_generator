# import json, glob
# rows = {}
# for l in open('output/conversations.jsonl', encoding='utf-8'):
#     r = json.loads(l); rows[r['record_id']] = r
# for f in sorted(glob.glob('output/corpus_failures/case_00000136_zh_session_2*.json')):
#     d = json.load(open(f, encoding='utf-8'))
#     r = json.loads(d['raw_response'])
#     turns = rows['case_00000136_zh']['sessions'][1]['turns']
#     ta = r.get('turn_annotations', [])
#     ids = [a.get('turn_id') for a in ta]
#     print(f[-30:], 'annotations', len(ta), 'turns', len(turns),
#           'dup ids', len(ids) - len(set(ids)),
#           'ids match', set(ids) == {t['turn_id'] for t in turns},
#           'summaries', bool(r.get('session_summaries')),
#           'state ids', sorted({u.get('participant_id') for u in r.get('participant_state_updates', []) if isinstance(u, dict)}))


import json, glob
rows = {}
for l in open('output/conversations.jsonl', encoding='utf-8'):
    r = json.loads(l); rows[r['record_id']] = r
rid = 'case_00000136_zh'
turns = rows[rid]['sessions'][1]['turns']
pm = {}
exp = {}
for t in turns:
    spk = str(t.get('speaker', '')).strip().lower()
    exp[t['turn_id']] = t.get('participant_id') or pm.setdefault(spk, f'{rid}::participant::{spk}')
for f in sorted(glob.glob(f'output/corpus_failures/{rid}_session_2*.json')):
    r = json.loads(json.load(open(f, encoding='utf-8'))['raw_response'])
    bad = [(a.get('turn_id'), a.get('participant_id'), exp.get(a.get('turn_id')))
           for a in r['turn_annotations'] if a.get('participant_id') != exp.get(a.get('turn_id'))]
    print(f[-30:], 'mismatches:', bad)