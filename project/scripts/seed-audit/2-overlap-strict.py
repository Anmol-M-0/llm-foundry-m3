import csv,gzip,sys,re,collections as C
csv.field_size_limit(10**9);d=sys.argv[1]
D=list(csv.DictReader(gzip.open(d+'/decisions.csv.gz','rt')))
cand=C.defaultdict(list)
for r in csv.DictReader(gzip.open(d+'/candidates.csv.gz','rt')): cand[r['example_id']].append(r)
skip={'example_id','option_order','action_id'}
def tgt(r): return tuple(sorted(c['action_text'] for c in cand[r['example_id']] if c['is_target']=='1'))
def full(r): return (r['state_text'],r['instruction'],tuple(sorted(tuple(v for k,v in c.items() if k not in skip) for c in cand[r['example_id']])))
def text(r): return (r['state_text'],r['instruction'],tgt(r))
F={full(r) for r in D if r['split']=='train'};T={text(r) for r in D if r['split']=='train'}
n=C.Counter();a=C.Counter();b=C.Counter();ex={}
for r in D:
  k=(r['task_family'],r['split']);n[k]+=1;h=full(r) in F;a[k]+=h;b[k]+=text(r) in T
  if h and r['split']=='test':ex.setdefault(r['task_family'],r)
for s in('validation','test','ood'):
  print(s,'TOTAL full',sum(v for k,v in a.items() if k[1]==s),'state+instr+answer',sum(v for k,v in b.items() if k[1]==s))
for k in sorted(n):
  if k[1]!='train':print(k,n[k],'full dup',a[k],'state+instr+answer dup',b[k])
eps=C.defaultdict(set)
for r in D:
  if r['episode_id']:eps[r['episode_id']].add(r['split'])
print('episodes spanning splits',sum(len(v)>1 for v in eps.values()),len(eps))
for f,r in ex.items():print(f,'|',r['state_text'][:200],'|',r['instruction'][:150],'|',tgt(r))
print('train full distinct',len(F))
lens=C.defaultdict(list)
for r in D: lens['x'].append(len(r['state_text'])+len(r['instruction'])+sum(len(c['action_text']) for c in cand[r['example_id']]))
l=sorted(lens['x']);print('chars p50 p90 max',l[60000],l[108000],l[-1]); print('>26 options',sum(len(v)>26 for v in cand.values()))
