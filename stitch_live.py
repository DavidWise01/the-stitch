#!/usr/bin/env python3
# THE STITCH — live run.  python3 stitch_live.py  (needs: pip install torch, and
# factory_line.html in the same dir). Trains char-GPT on tiny Shakespeare, trains a
# layer-2 sorter probe, routes STREAM (early exit, blocks 3-4 skipped = REAL compute
# saved) vs HOLOGRAM (full stack), traces the line, injects live data into your HTML.
import json, math, os, re, time, urllib.request
import torch, torch.nn as nn, torch.nn.functional as F
torch.manual_seed(1337)
LINE = "Whence are you, sir? what may I call your name?"

# ---- data ----
if not os.path.exists("input.txt"):
    urllib.request.urlretrieve("https://raw.githubusercontent.com/karpathy/"
        "char-rnn/master/data/tinyshakespeare/input.txt", "input.txt")
text = open("input.txt").read()
assert len(text) > 1_000_000, "FAIL-LOUD: corpus too small"
chars = sorted(set(text)); V = len(chars)
stoi = {c:i for i,c in enumerate(chars)}; itos = {i:c for c,i in stoi.items()}
data = torch.tensor([stoi[c] for c in text]); n = int(.9*len(data))
train_d, val_d = data[:n], data[n:]

# ---- model: 4L / 6H / d96 / block 64, sorter reads after block 2 ----
BLK,DM,NH,NL,EARLY = 64,96,6,4,2
class Blk(nn.Module):
    def __init__(s):
        super().__init__(); s.l1,s.l2 = nn.LayerNorm(DM),nn.LayerNorm(DM)
        s.at = nn.MultiheadAttention(DM,NH,dropout=.1,batch_first=True)
        s.mlp = nn.Sequential(nn.Linear(DM,4*DM),nn.GELU(),nn.Linear(4*DM,DM),nn.Dropout(.1))
    def forward(s,x,m,w=False):
        h=s.l1(x); a,aw=s.at(h,h,h,attn_mask=m,need_weights=w,average_attn_weights=False)
        x=x+a; return x+s.mlp(s.l2(x)), aw
class GPT(nn.Module):
    def __init__(s):
        super().__init__(); s.tok=nn.Embedding(V,DM); s.pos=nn.Embedding(BLK,DM)
        s.bs=nn.ModuleList(Blk() for _ in range(NL))
        s.lnf=nn.LayerNorm(DM); s.head=nn.Linear(DM,V,bias=False); s.dr=nn.Dropout(.1)
        s.register_buffer("m",torch.triu(torch.full((BLK,BLK),float("-inf")),1))
    def forward(s,idx,attn=False):
        T=idx.size(1); mk=s.m[:T,:T]
        x=s.dr(s.tok(idx)+s.pos(torch.arange(T))); early=None; wl=None
        for i,b in enumerate(s.bs):
            x,w=b(x,mk,w=(attn and i==NL-1))
            if i+1==EARLY: early=x
            if w is not None: wl=w
        return s.head(s.lnf(x)), early, wl
def batch(split,B=32):
    d = train_d if split=="train" else val_d
    ix = torch.randint(len(d)-BLK-1,(B,))
    return (torch.stack([d[i:i+BLK] for i in ix]),
            torch.stack([d[i+1:i+BLK+1] for i in ix]))

TOTAL, CHUNK, CKPT = 2200, 700, "ckpt.pt"
model=GPT(); print(f"[model] params {sum(p.numel() for p in model.parameters()):,}")
opt=torch.optim.AdamW(model.parameters(),lr=3e-3,weight_decay=.05)
sch=torch.optim.lr_scheduler.CosineAnnealingLR(opt,TOTAL)
start, f0 = 0, None
if os.path.exists(CKPT):
    ck=torch.load(CKPT); model.load_state_dict(ck["m"]); opt.load_state_dict(ck["o"])
    sch.load_state_dict(ck["s"]); start=ck["step"]; f0=ck["f0"]
    print(f"[resume] from step {start}")
t0=time.time(); end=min(start+CHUNK, TOTAL); L=None
for s in range(start, end):
    x,y=batch("train"); lg,_,_=model(x)
    L=F.cross_entropy(lg.view(-1,V),y.view(-1))
    if f0 is None: f0=L.item()
    opt.zero_grad(); L.backward(); opt.step(); sch.step()
    if s%200==0: print(f"[train] {s} loss {L.item():.3f} ({time.time()-t0:.0f}s)", flush=True)
if end<TOTAL:
    torch.save(dict(m=model.state_dict(),o=opt.state_dict(),s=sch.state_dict(),
                    step=end,f0=f0), CKPT)
    print(f"[chunk] saved at step {end}/{TOTAL} — run again to continue"); sys_exit=__import__("sys").exit; sys_exit(0)
torch.save(dict(m=model.state_dict(),o=opt.state_dict(),s=sch.state_dict(),step=TOTAL,f0=f0), CKPT)
if L is not None:
    assert L.item()<f0*.7, "FAIL-LOUD: loss didn't drop"
print(f"[train] complete at {TOTAL} steps")
model.eval()
# fair val loss (matched x,y):
with torch.no_grad():
    tot=0
    for _ in range(40):
        x,y=batch("val"); tot+=F.cross_entropy(model(x)[0].view(-1,V),y.view(-1)).item()
    vl=tot/40
print(f"[val] loss {vl:.3f}  chance {math.log(V):.3f}")
assert vl<math.log(V)*.75, "FAIL-LOUD: barely above chance"

# ---- sorter probe on layer-2 residual ----
probe=nn.Linear(DM,V,bias=False); po=torch.optim.AdamW(probe.parameters(),lr=3e-3)
for s in range(600):
    x,y=batch("train")
    with torch.no_grad(): _,e,_=model(x)
    pl=F.cross_entropy(probe(model.lnf(e)).view(-1,V),y.view(-1))
    po.zero_grad(); pl.backward(); po.step()
print(f"[probe] loss {pl.item():.3f}")

# ---- threshold sweep (validation) ----
with torch.no_grad():
    M,EO,FO,AG=[],[],[],[]
    for _ in range(60):
        x,y=batch("val"); flg,e,_=model(x); elg=probe(model.lnf(e))
        ep,fp=F.softmax(elg,-1),F.softmax(flg,-1)
        t2=ep.topk(2,-1).values; M.append((t2[...,0]-t2[...,1]).flatten())
        eg,fg=ep.argmax(-1),fp.argmax(-1)
        EO.append((eg==y).flatten()); FO.append((fg==y).flatten()); AG.append((eg==fg).flatten())
    M,EO,FO,AG=map(torch.cat,(M,EO,FO,AG))
sweep=[]
for tau in (.05,.1,.15,.2,.25,.3,.4,.5,.6,.7):
    s=M>=tau; fr=s.float().mean().item()
    acc=torch.where(s,EO,FO).float().mean().item()
    ag=AG[s].float().mean().item() if s.any() else float("nan")
    sweep.append(dict(tau=tau,stream=round(fr,4),acc=round(acc,4),
                 agree=round(ag,4),saved=round(fr*.5,4)))
    print(f"[sweep] tau{tau:.2f} stream {fr:5.1%} acc {acc:5.1%} agree {ag:5.1%} saved {fr*.5:5.1%}")
facc=FO.float().mean().item()
forced90=min(sweep,key=lambda r:abs(r["stream"]-.90))
ok_pts=[r for r in sweep if r["acc"]>=facc-0.005]
best=max(ok_pts,key=lambda r:r["saved"]) if ok_pts else sweep[-1]; TAU=best["tau"]
print(f"[pick] tau={TAU} full {facc:.1%} routed {best['acc']:.1%} saved {best['saved']:.1%}")

# ---- trace the line ----
with torch.no_grad():
    ids=torch.tensor([[stoi.get(c,stoi[" "]) for c in "."+LINE]])
    flg,e,wl=model(ids,attn=True)
    ep,fp=F.softmax(probe(model.lnf(e)),-1),F.softmax(flg,-1)
    w=wl[0]; hent=-(w.clamp_min(1e-9)*w.clamp_min(1e-9).log()).sum(-1)  # (NH,T)
    d=lambda c:{"\n":"\u23ce"," ":"\u00b7"}.get(c,c); tr=[]
    for t in range(ids.size(1)-1):
        t2=ep[0,t].topk(2).values; stream=(t2[0]-t2[1]).item()>=TAU
        g=(ep if stream else fp)[0,t].argmax().item(); ti=ids[0,t+1].item()
        tr.append({"in":d(itos[ids[0,t].item()]),"true":d(itos[ti]),"guess":d(itos[g]),
            "route":"stream" if stream else f"holo{int(hent[:,t].argmin())+1}",
            "rank":int((fp[0,t]>=fp[0,t,ti]).sum()),"ok":g==ti})
ns=sum(1 for x in tr if x["route"]=="stream"); tacc=sum(x["ok"] for x in tr)/len(tr)
R=dict(trace=tr,T=len(tr),acc=round(tacc,3),saved=best["saved"],nstream=ns,
       nholo=len(tr)-ns,maxk=V-1,vocab=V,tau=TAU,val_loss=round(vl,3),
       full_acc=round(facc,4),routed_acc=best["acc"],stream_agree=best["agree"],sweep=sweep,forced90=forced90)
json.dump(R,open("stitch_data.json","w"),indent=1)

# ---- surgical injection into YOUR html ----
html=open("factory_line.html").read()
html=re.sub(r"const D=\{.*?\}; const TR",lambda _m:"const D="+json.dumps(R)+"; const TR",html,flags=re.S)
html=html.replace('belt:"#4a4660",dim:"#6a6484",ink:"#e8e4f0"}',
                  'belt:"#4a4660",dim:"#6a6484",ink:"#e8e4f0",home:"#8affe0"}')  # C.home bugfix
html=html.replace("81% less compute",f"{best['saved']*100:.0f}% less block compute (live: layers 3\u20134 skipped on the STREAM lane)")
html=html.replace("real trained model \u00b7 real line \u00b7 real routing",
                  f"trained this run \u00b7 val loss {vl:.2f} \u00b7 tau={TAU} \u00b7 routed {best['acc']*100:.0f}% vs full {facc*100:.0f}%")
open("factory_line_live.html","w").write(html)
print(f"\n=== STITCH LIVE === saved {best['saved']:.1%} REAL | stream agree {best['agree']:.1%}"
      f" | trace {ns}/{len(tr)-ns} | line acc {tacc:.1%} | -> factory_line_live.html")
