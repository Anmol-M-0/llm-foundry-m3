import csv,gzip,sys,collections as C
csv.field_size_limit(10**9)
d=sys.argv[1]
D=list(csv.DictReader(gzip.open(d+'/decisions.csv.gz','rt')))
print(D[0].keys())
cand=C.defaultdict(list)
for r in csv.DictReader(gzip.open(d+'/candidates.csv.gz','rt')): cand[r['example_id']].append(r)
print(len(D),sum(map(len,cand.values())))
sk=[k for k in D[0] if 'split' in k][0]; print(C.Counter(r[sk] for r in D))
fam=[k for k in D[0] if 'family' in k][0]
tk=[k for k in D[0] if k in('state','context','state_text')]
q=[k for k in D[0] if 'question' in k or 'objective' in k]
print(fam,tk,q)
def key(r): return (r[tk[0]] if tk else '')+'|'+(r[q[0]] if q else '')+'|'+'|'.join(sorted(c['action_text'] for c in cand[r['example_id']]))
tr={key(r) for r in D if r[sk]=='train'}
print('distinct train',len(tr))
o=C.Counter();n=C.Counter();L=C.defaultdict(list);pos=C.defaultdict(C.Counter);K=C.defaultdict(list)
for r in D:
  f=(r[sk],r[fam]);n[f]+=1;o[f]+=key(r) in tr;L[r[fam]].append(len(key(r)));K[r[fam]].append(len(cand[r['example_id']]))
  t=[i for i,c in enumerate(cand[r['example_id']]) if c['is_target']=='1'];pos[r[fam]][tuple(t)]+=1
for f in sorted(n):
  if f[0]!='train':print(f,n[f],'verbatim in train',o[f])
for f in L:
  l=sorted(L[f]);print(f,'chars med/max',l[len(l)//2],l[-1],'opts max',max(K[f]),'mean %.1f'%(sum(K[f])/len(K[f])),'top pos',pos[f].most_common(3))
