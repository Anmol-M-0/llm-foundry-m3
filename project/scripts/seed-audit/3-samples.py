import csv,gzip,collections as C,sys
D=list(csv.DictReader(gzip.open('data/decisions.csv.gz','rt')))
cand=C.defaultdict(list)
for r in csv.DictReader(gzip.open('data/candidates.csv.gz','rt')): cand[r['example_id']].append(r)
seen=set()
for r in D:
  for k in [(r['task_family'],r['split'] if r['split']=='ood' else 'x')]:
    if k in seen: continue
    seen.add(k)
    print('\n##',k,{a:b for a,b in r.items() if b and a not in('state_text','instruction','split')});print('S:',r['state_text'][:700]);print('I:',r['instruction'][:500])
    for c in cand[r['example_id']][:4]: print('   ',{a:b for a,b in c.items() if b and a!='example_id'})
for f in sorted({r['task_family'] for r in D}):
  R=[r for r in D if r['task_family']==f]
  print(f,'templates',len({r['template_id'] for r in R}),'distinct (state,instr)',len({(r['state_text'],r['instruction']) for r in R}),'distinct instr',len({r['instruction'] for r in R}),'invalid cands',sum(c['is_valid']!='1' for r in R for c in cand[r['example_id']]))
