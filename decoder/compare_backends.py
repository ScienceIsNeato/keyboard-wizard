"""Claude vs GPT, basic vs rich evidence, on the revealed runs. Run from the repo root.

  .venv/bin/python decoder/compare_backends.py            # both models, both evidence kinds
  .venv/bin/python decoder/compare_backends.py gpt rich   # just one combination
"""
import json, sys, time, numpy as np
from pathlib import Path
sys.path.insert(0, '.')
from decoder import service
from decoder.acoustic import load, label_peaks, Model
from decoder.language import raw_text, decode_words
from decoder import reader
from score import distance, words
sim=lambda r,p:1-distance(r,p)/len(r); wsim=lambda r,p:1-distance(words(r),words(p))/max(1,len(words(r)))
ev={}
r12,r13=load(Path('original/r12')),load(Path('original/r13'))
lab,_=label_peaks(r12,json.loads(Path('decoder/bench_keys12.json').read_text()))
m=Model().fit([r12],[lab]); idx,pp,P=m.decode(r13); t,a=decode_words(P,m.classes,press=pp)
ev['rec 13']=({"raw":raw_text(P,m.classes),"words":a,"press_detail":service.press_detail(r13,idx,pp,P,m.classes)},Path('results/13-original.txt').read_text().strip())
for s in ['20261217-023411-blind','20261217-131728-blind','20261217-134742-blind']:  # 13:28 kept out: the honest test
    d=Path('sessions')/s
    if not d.exists(): continue
    dec=service.decode_session(d,Path('sessions'))
    ev[s[9:13]]=(dec,json.loads((d/'original.json').read_text())['text'])
backends=[a for a in sys.argv[1:] if a in ('claude','gpt')] or ['claude','gpt']
modes=[a for a in sys.argv[1:] if a in ('basic','rich')] or ['basic','rich']
combos=[(b,e) for b in backends for e in modes]
rows=[]
for name,(dec,ref) in ev.items():
    for b,e in combos:
        t0=time.time()
        try: r=reader.read(dec,backend=b,evidence=e)
        except Exception as e: print(name,b,'ERROR',type(e).__name__,str(e)[:200],flush=True); continue
        rows.append((name,b+'/'+e,sim(ref,r['text']),wsim(ref,r['text']),r['cost_usd'],r['model']))
        print(f"{name:7s} {b+'/'+e:12s} chars {rows[-1][2]:.1%} words {rows[-1][3]:.1%} ${r['cost_usd']:.3f} {time.time()-t0:.0f}s {r['model']}\n        {r['text']}",flush=True)
for b in [f"{b}/{e}" for b,e in combos]:
    R=[r for r in rows if r[1]==b]
    if R: print(f"MEAN {b}: chars {np.mean([r[2] for r in R]):.1%} words {np.mean([r[3] for r in R]):.1%} total ${sum(r[4] for r in R):.2f} over {len(R)} runs")
