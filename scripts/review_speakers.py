#!/usr/bin/env python3
"""Offline speaker review page for a push-to-talk recording.

    python scripts/review_speakers.py audio0.wav [--json transcript.json] [--speakers 4]

Writes <audio>_review.html. Open it in a browser, choose the same audio file, correct a few lines per speaker,
press "Relabel the rest", check the highlighted lines and save the transcript. Nothing leaves the machine.
Every *.onnx voice model given with --models (default: all nemo_* / wespeaker_* in models/diarization) gets a vote.
"""
import argparse
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
from voice.diarize import load_audio  # noqa: E402
from voice.transcribe import radio  # noqa: E402


def unit(m):
    return m / (np.linalg.norm(m, axis=-1, keepdims=True) + 1e-9)


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("audio")
    ap.add_argument("--json", help="transcript JSON written by `transcribe file` for the same audio")
    ap.add_argument("--speakers", type=int, default=0)
    ap.add_argument("--models", nargs="*")
    args = ap.parse_args()
    folder = ROOT / "models" / "diarization"
    models = args.models or sorted(str(p) for p in [*folder.glob("nemo_*.onnx"), *folder.glob("wespeaker_*.onnx")])
    if not models:
        sys.exit("No voice model found: run  python scripts/download_models.py --radio")

    audio = load_audio(args.audio)
    txs = radio.find_transmissions(audio)
    long_enough = np.array([t.duration >= 2.5 for t in txs])
    if long_enough.sum() < 8:
        long_enough[:] = True
    vectors = []
    for model in models:
        print(f"Voice fingerprints: {Path(model).name} ({len(txs)} transmissions)", flush=True)
        found = radio.embed_transmissions(audio, txs, model)
        size = next(len(v) for v in found if v is not None)
        vectors.append(unit(np.array([v if v is not None else np.zeros(size) for v in found])))
    joined = np.hstack(vectors) / np.sqrt(len(vectors))
    count = args.speakers or radio.estimate_voices(joined[long_enough])

    def assign(v):
        groups = radio.spectral_cluster(v[long_enough], count)
        centres = unit(np.array([v[long_enough][groups == g].mean(0) for g in range(count)]))
        return np.argmax(v @ centres.T, axis=1)

    main_labels = assign(joined)
    order = {}
    guess = [order.setdefault(int(g), len(order)) for g in main_labels]
    doubtful = np.array([t.duration < 1.5 for t in txs])
    for v in vectors:  # each model alone, matched to the combined grouping by majority
        own = assign(v)
        same = {g: np.bincount(main_labels[own == g], minlength=count).argmax() for g in np.unique(own)}
        doubtful |= np.array([same[g] for g in own]) != main_labels

    text = [""] * len(txs)
    if args.json:
        data = json.loads(Path(args.json).read_text(encoding="utf-8"))
        for seg in data["segments"] if isinstance(data, dict) else data:
            overlap = [min(t.end, seg["end"]) - max(t.start, seg["start"]) for t in txs]
            best = int(np.argmax(overlap))
            text[best] = f'{text[best]} {seg["text"]}'.strip()

    rows = [[round(t.start, 2), round(t.end, 2), g, int(d), x] for t, g, d, x in zip(txs, guess, doubtful, text)]
    similarity = np.round(joined @ joined.T, 3).tolist()
    payload = json.dumps({"rows": rows, "sim": similarity, "count": count}).replace("<", "\\u003c")
    out = Path(args.audio).with_name(Path(args.audio).stem + "_review.html")
    out.write_text(PAGE.replace("__DATA__", payload), encoding="utf-8")
    print(f"{out}: {len(txs)} transmissions, {count} speakers, {int(doubtful.sum())} doubtful")


PAGE = """<!doctype html><meta charset="utf-8"><title>Speaker review</title>
<style>
:root{color-scheme:light dark}body{font:14px sans-serif;margin:12px}
#bar{position:sticky;top:0;background:Canvas;padding:8px 0;border-bottom:1px solid gray}
.r{display:flex;gap:8px;align-items:center;padding:4px;border-bottom:1px solid #8884}
.d{background:#f5a62333}.c{border-left:4px solid #2a2}.t{flex:1}
</style>
<div id="bar">1. Audio: <input type="file" id="f" accept="audio/*"> <audio id="a" controls></audio><br>
2. Fix or tick a few lines for EVERY speaker, then <button id="re">Relabel the rest</button>
3. <button id="save">Save transcript</button>
<label><input type="checkbox" id="only"> only doubtful</label>
<div id="names"></div><div id="info"></div></div><div id="list"></div>
<script>
const D=__DATA__,a=document.getElementById('a'),list=document.getElementById('list');
let n=D.count,stop=0;
const R=D.rows.map(r=>({s:r[0],e:r[1],g:r[2],d:!!r[3],x:r[4],ok:false}));
const names=Array.from({length:12},(_,i)=>'Speaker '+(i+1));
const time=s=>new Date(s*1000).toISOString().slice(11,23);
document.getElementById('f').onchange=e=>a.src=URL.createObjectURL(e.target.files[0]);
a.ontimeupdate=()=>{if(stop&&a.currentTime>=stop){a.pause();stop=0}};
function draw(){
  const nm=document.getElementById('names');nm.textContent='Names: ';
  for(let i=0;i<n;i++){const t=document.createElement('input');t.value=names[i];t.size=10;
    t.onchange=()=>{names[i]=t.value;draw()};nm.append(t)}
  const add=document.createElement('button');add.textContent='+ speaker';add.onclick=()=>{if(n<12){n++;draw()}};nm.append(add);
  const only=document.getElementById('only').checked;list.textContent='';
  R.forEach(r=>{if(only&&!(r.d&&!r.ok))return;
    const row=document.createElement('div');row.className='r'+(r.ok?' c':r.d?' d':'');
    const p=document.createElement('button');p.textContent='\\u25B6 '+time(r.s);
    p.onclick=()=>{a.currentTime=r.s;stop=r.e;a.play()};
    const sel=document.createElement('select');
    for(let i=0;i<n;i++)sel.add(new Option(names[i],i));
    sel.value=r.g;sel.onchange=()=>{r.g=+sel.value;r.ok=true;draw()};
    const ok=document.createElement('input');ok.type='checkbox';ok.checked=r.ok;ok.title='confirmed';
    ok.onchange=()=>{r.ok=ok.checked;draw()};
    const x=document.createElement('input');x.className='t';x.value=r.x;x.onchange=()=>r.x=x.value;
    row.append(p,sel,ok,x);list.append(row)});
  document.getElementById('info').textContent=R.length+' transmissions, '+R.filter(r=>r.ok).length+' confirmed, '+
    R.filter(r=>r.d&&!r.ok).length+' doubtful left';
}
document.getElementById('re').onclick=()=>{
  const ex=Array.from({length:n},()=>[]);R.forEach((r,i)=>{if(r.ok)ex[r.g].push(i)});
  if(ex.some(e=>!e.length)){alert('Confirm at least one line for every speaker (3 to 5 long ones is better).');return}
  R.forEach((r,i)=>{if(r.ok)return;
    const sc=ex.map(e=>{const v=e.map(j=>D.sim[i][j]).sort((p,q)=>q-p).slice(0,5);return v.reduce((p,q)=>p+q)/v.length});
    const sorted=[...sc].sort((p,q)=>q-p);r.g=sc.indexOf(sorted[0]);
    r.d=r.e-r.s<1.5||(n>1&&sorted[0]-sorted[1]<0.08)});
  draw()};
document.getElementById('only').onchange=draw;
document.getElementById('save').onclick=()=>{
  const out=R.map(r=>'['+time(r.s)+' --> '+time(r.e)+'] '+names[r.g]+(r.d&&!r.ok?' (?)':'')+': '+(r.x||'')).join('\\n');
  const l=document.createElement('a');l.href=URL.createObjectURL(new Blob([out],{type:'text/plain'}));
  l.download='transcript_reviewed.txt';l.click()};
draw();
</script>"""

if __name__ == "__main__":
    main()
