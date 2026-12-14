"""LIVE view: watch signals flow through YOUR trained network while it fixes a sentence.

Run:  python -m fixit.live_view "She are happy."
      python -m fixit.live_view                    (it asks you to type a sentence)

It runs your real model, records what every layer's neurons output for every letter
it writes, saves plots/live.html and opens it in your browser.

Important: the WEIGHTS (the line strengths learned in training) are frozen - they never
change when you ask a question. What changes is the ACTIVATIONS: the values each neuron
outputs for YOUR sentence. That is what you see moving.
"""

import json
import sys
import webbrowser
from pathlib import Path

import torch

from ask import load_model
from fixit.model2 import padding_mask, causal_mask

OUT = Path("plots/live.html")
K = 5  # neurons shown per column


@torch.no_grad()
def record(model, tok, sentence):
    src = torch.tensor([tok.encode(sentence)], dtype=torch.long)
    out_ids = model.generate(src, tok.bos_id, tok.eos_id, max_new=len(sentence) + 20)[
        0
    ].tolist()
    answer = tok.decode(out_ids)

    tgt = [tok.bos_id] + tok.encode(answer, add_special_tokens=False) + [tok.eos_id]
    tgt_in = torch.tensor([tgt[:-1]], dtype=torch.long)

    acts = {}

    def hook(name):
        def fn(_m, _i, out):
            acts[name] = (out[0] if isinstance(out, tuple) else out)[
                0
            ].detach()  # (L, D)

        return fn

    parts = [("Embedding", model.decoder.emb)]
    parts += [(f"Encoder {i + 1}", l) for i, l in enumerate(model.encoder.layers)]
    parts += [(f"Decoder {i + 1}", l) for i, l in enumerate(model.decoder.layers)]
    handles = [m.register_forward_hook(hook(n)) for n, m in parts]
    logits = model(src, tgt_in)[0]  # (T, V)
    for h in handles:
        h.remove()
    probs = logits.softmax(-1)

    # pick the K neurons that change the most across the sentence, per column
    def show(c):
        return "␣" if c == " " else c

    cols = []
    for name, _ in parts:
        a = acts[name]
        idx = a.std(0).topk(K).indices.sort().values
        enc = name.startswith("Encoder")
        steps = []
        for t in range(tgt_in.size(1)):
            v = a.mean(0) if enc else a[t]  # encoder: notes about the whole sentence
            steps.append([round(v[i].item(), 3) for i in idx])
        scale = max(1e-6, max(abs(x) for s in steps for x in s))
        cols.append(
            {
                "name": name,
                "neurons": [int(i) for i in idx],
                "steps": steps,
                "scale": round(scale, 3),
                "size": a.size(1),
                "fixed": enc,
            }
        )

    written = [
        show(tok.itos[i]) for i in tgt[:-1]
    ]  # what the decoder reads at each step
    out_steps = []
    for t in range(tgt_in.size(1)):
        p, i = probs[t].topk(3)
        name = lambda k: "<EOS>" if k == tok.eos_id else show(tok.itos[k])
        out_steps.append([[name(k.item()), round(v.item(), 4)] for v, k in zip(p, i)])

    return {
        "sentence": sentence,
        "answer": answer,
        "written": written,
        "cols": cols,
        "out": out_steps,
        "vocab": len(tok.vocabulary),
    }


HTML = r"""<!doctype html><html><head><meta charset="utf-8"><title>FixIt live</title>
<style>
body{font-family:-apple-system,Segoe UI,sans-serif;background:#fff;color:#111;margin:24px}
h1{font-weight:500;font-size:26px;margin:0 0 4px} .sub{color:#666;margin:0 0 14px}
.bar{display:flex;gap:10px;align-items:center;margin:8px 0 4px;flex-wrap:wrap}
button{font-size:14px;padding:6px 14px;border:1px solid #bbb;background:#fff;border-radius:8px;cursor:pointer}
.mono{font-family:Menlo,monospace;font-size:20px;letter-spacing:1px}
.cur{background:#FFE7A3;border-radius:3px}
@keyframes flow{to{stroke-dashoffset:-24}}
.flow{stroke-dasharray:6 6;animation:flow .9s linear infinite}
</style></head><body>
<h1>My FixIt neural network — live</h1>
<p class="sub">Circle colour = the neuron's value for your sentence (teal = positive, orange = negative). Moving lines = signal flowing; brighter = stronger signal. The learned weights stay frozen.</p>
<div class="bar"><span>you:</span><span class="mono" id="inp"></span></div>
<div class="bar"><span>model writing:</span><span class="mono" id="wr"></span></div>
<svg id="svg" width="100%" viewBox="0 0 1400 575"></svg>
<div class="bar">
 <button id="play">Pause</button><button id="prev">◀ letter</button><button id="next">letter ▶</button>
 <input type="range" id="slider" min="0" value="0" style="flex:1"><span id="lbl"></span>
</div>
<script>
const D = __DATA__;
const T = D.written.length, cols = D.cols, n = cols.length + 2;
const svg = document.getElementById('svg'), NS = 'http://www.w3.org/2000/svg';
const X = c => 70 + c * (1230 / (n - 1)), Y0 = 130, DY = 78;
const ys = k => Array.from({length:k}, (_, j) => Y0 + j * DY + (5 - k) * DY / 2);
function el(t, a){const e=document.createElementNS(NS,t);for(const k in a)e.setAttribute(k,a[k]);return e;}
function color(v){const a=Math.min(1,Math.abs(v));return v>=0?`rgba(32,201,196,${0.15+0.85*a})`:`rgba(240,120,50,${0.15+0.85*a})`;}
let t = 0, playing = true;
const slider = document.getElementById('slider'); slider.max = T - 1;
function draw(){
  svg.innerHTML = '';
  const layers = [{name:'letter in', vals:null}, ...cols.map(c=>({name:c.name, vals:c.steps[t].map(v=>v/c.scale), raw:c.steps[t], size:c.size, fixed:c.fixed})), {name:'next letter', vals:null}];
  const pos = layers.map((L,c)=>ys(c==0?5:(c==n-1?3:5)));
  for(let c=0;c<n-1;c++){
    pos[c].forEach((y1,i)=>pos[c+1].forEach((y2,j)=>{
      const s = c==0 ? (i==4?1:0.15) : Math.abs(layers[c].vals[i]);
      const ln = el('line',{x1:X(c)+26,y1,x2:X(c+1)-26,y2,stroke:c==0?'#0A63F6':(c==n-2?'#7FA8FF':'#20C9C4'),
        'stroke-width':0.6+2.4*s,opacity:0.08+0.8*s,class:s>0.25?'flow':''});
      svg.appendChild(ln);}));
  }
  layers.forEach((L,c)=>{
    svg.appendChild(el('text',{x:X(c),y:80,'text-anchor':'middle','font-size':15})).textContent = L.name;
    pos[c].forEach((y,j)=>{
      let fill='#42D9D4', txt='';
      if(c==0){const ch=D.written[t-4+j]; fill=j==4?'#0A63F6':'#9DBDFB'; txt=ch===undefined?'':(ch==='<BOS>'?'▶':ch); if(ch===undefined)fill='#EEE';}
      else if(c==n-1){const o=D.out[t][j]; fill=j==0?'#1D9E75':'#B5C9F5'; txt=o[0];}
      else {fill=color(L.vals[j]); txt=L.raw[j].toFixed(2);}
      svg.appendChild(el('circle',{cx:X(c),cy:y,r:26,fill}));
      const tx = el('text',{x:X(c),y:y+5,'text-anchor':'middle','font-size':c==0||c==n-1?17:12,fill:(c==0||c==n-1)?'#fff':'#111','font-weight':c==0||c==n-1?'bold':'normal'}); tx.textContent=txt; svg.appendChild(tx);
      if(c==n-1){const p=el('text',{x:X(c)+34,y:y+5,'font-size':13,fill:'#333'});p.textContent=(D.out[t][j][1]*100).toFixed(1)+'%';svg.appendChild(p);}
    });
    const sz = c==0?['letters so far','(current = dark)']:(c==n-1?[`${D.vocab} scores`,'(top 3 shown)']:[`${L.size} neurons`,L.fixed?'(5 shown, fixed)':'(5 shown)']);
    sz.forEach((line,k)=>{svg.appendChild(el('text',{x:X(c),y:530+k*15,'text-anchor':'middle','font-size':11,fill:'#777'})).textContent = line;});
  });
  document.getElementById('inp').textContent = D.sentence;
  const done = D.answer.slice(0, t), nxt = D.out[t][0][0];
  document.getElementById('wr').innerHTML = done.replace(/&/g,'&amp;').replace(/</g,'&lt;') + `<span class="cur">${nxt==='<EOS>'?'⏎':nxt}</span>`;
  slider.value = t; document.getElementById('lbl').textContent = `letter ${t+1} / ${T}`;
}
document.getElementById('play').onclick=()=>{playing=!playing;document.getElementById('play').textContent=playing?'Pause':'Play';};
document.getElementById('prev').onclick=()=>{t=(t-1+T)%T;draw();};
document.getElementById('next').onclick=()=>{t=(t+1)%T;draw();};
slider.oninput=()=>{t=+slider.value;draw();};
setInterval(()=>{if(playing){t=(t+1)%T;draw();}},1400);
draw();
</script></body></html>"""


def main():
    model, tok = load_model()
    sentence = " ".join(sys.argv[1:]).strip() or input("type a sentence: ").strip()
    data = record(model, tok, sentence)
    OUT.parent.mkdir(exist_ok=True)
    OUT.write_text(
        HTML.replace("__DATA__", json.dumps(data, ensure_ascii=False)), encoding="utf-8"
    )
    print(
        f"you   : {sentence}\nmodel : {data['answer']}\nsaved {OUT}  - opening in your browser..."
    )
    webbrowser.open(OUT.resolve().as_uri())


if __name__ == "__main__":
    main()
