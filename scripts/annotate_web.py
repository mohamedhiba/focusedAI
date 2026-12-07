# scripts/annotate_web.py — the annotation tool as a local web page (works in any browser, and for
# computer-use agents, which handle browsers better than native windows).
#
#   python scripts/annotate_web.py            # then open http://127.0.0.1:8765
#
# Serves only on 127.0.0.1. Labels are written to clips/<id>/labels.json exactly like scripts/annotate.py.
import argparse
import json
import os
import sys
import threading
from collections import OrderedDict
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from urllib.parse import unquote, urlparse

import cv2

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from focusedai.clips import list_clips, load_clip, save_labels  # noqa: E402

CLIPS_DIR = "clips"
_cache = OrderedDict()          # clip_id -> list of JPEG bytes (keep 2 clips in memory)
_lock = threading.Lock()


def frames_of(cid):
    with _lock:
        if cid in _cache:
            _cache.move_to_end(cid)
            return _cache[cid]
    cap = cv2.VideoCapture(os.path.join(CLIPS_DIR, cid, "video.mp4"))
    out = []
    while True:
        ok, f = cap.read()
        if not ok:
            break
        out.append(cv2.imencode(".jpg", f, [cv2.IMWRITE_JPEG_QUALITY, 88])[1].tobytes())
    cap.release()
    with _lock:
        _cache[cid] = out
        while len(_cache) > 2:
            _cache.popitem(last=False)
    return out


def check_alternation(events, initial=0):
    state = initial
    for e in sorted(events, key=lambda e: e["t"]):
        want = "away" if state == 0 else "back"
        if e["type"] != want:
            return f"at {e['t']:.2f}s there is a {e['type'].upper()} event but {want.upper()} was expected"
        state = 1 if e["type"] == "away" else 0
    return None


class H(BaseHTTPRequestHandler):
    def log_message(self, *a):
        pass

    def send(self, code, body, ctype="application/json"):
        if isinstance(body, (dict, list)):
            body = json.dumps(body).encode()
        elif isinstance(body, str):
            body = body.encode()
        self.send_response(code)
        self.send_header("Content-Type", ctype)
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Cache-Control", "no-store")
        self.end_headers()
        self.wfile.write(body)

    def do_GET(self):
        p = [unquote(x) for x in urlparse(self.path).path.strip("/").split("/") if x]
        if not p:
            return self.send(200, PAGE, "text/html; charset=utf-8")
        if p == ["api", "clips"]:
            cl = list_clips(CLIPS_DIR, verified_only=False)
            return self.send(200, [dict(id=c.clip_id, status=c.labels.get("status"), events=len(c.labels["events"]),
                                        free=bool(c.labels.get("meta", {}).get("free"))) for c in cl])
        if len(p) == 3 and p[:2] == ["api", "clip"]:
            c = load_clip(os.path.join(CLIPS_DIR, p[2]))
            n = min(len(frames_of(c.clip_id)), len(c.t))
            return self.send(200, dict(id=c.clip_id, n=n, t=[round(float(x), 4) for x in c.t[:n]], labels=c.labels))
        if len(p) == 3 and p[0] == "frame":
            fr = frames_of(p[1])
            i = max(0, min(int(p[2].split(".")[0]), len(fr) - 1))
            return self.send(200, fr[i], "image/jpeg")
        self.send(404, {"error": "not found"})

    def do_POST(self):
        p = [x for x in urlparse(self.path).path.strip("/").split("/") if x]
        if len(p) == 3 and p[:2] == ["api", "save"]:
            body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
            d = os.path.join(CLIPS_DIR, p[2])
            lab = load_clip(d).labels
            lab["events"] = body["events"]
            if body.get("verify"):
                err = check_alternation(lab["events"], lab.get("initial", 0))
                if err:
                    save_labels(d, lab)
                    return self.send(200, {"ok": False, "message": "NOT VERIFIED: " + err})
                lab["status"] = "verified"
            save_labels(d, lab)
            return self.send(200, {"ok": True, "status": lab["status"],
                                   "message": f"Saved ({lab['status']}, {len(lab['events'])} events)"})
        self.send(404, {"error": "not found"})


PAGE = r"""<!doctype html><html><head><meta charset="utf-8"><title>ANNOTATE - focusedAI</title>
<style>
body{font-family:-apple-system,Helvetica,Arial,sans-serif;background:#1e1e1e;color:#eee;margin:12px}
button{font-size:15px;padding:8px 12px;margin:3px;background:#444;color:#fff;border:1px solid #aaa;border-radius:6px;cursor:pointer}
button:hover{background:#666} .row{margin:4px 0}
#wrap{display:flex;gap:16px} #help{max-width:430px;font-size:14px;line-height:1.45;color:#bcdcff}
#state{font-size:24px;font-weight:bold;margin:6px 0} #info{font-size:16px} #sel{font-size:16px;color:#ff0}
#msg{font-size:15px;color:#ffc878;min-height:20px} canvas{cursor:pointer;display:block;margin:6px 0}
select{font-size:15px;padding:6px}
</style></head><body>
<div class="row">Clip: <select id="clipsel"></select> <span id="progress"></span></div>
<div id="wrap"><div>
<div id="state">LABEL HERE: ?</div>
<img id="img" width="640" height="480" alt="video frame">
</div><div id="help"><b>HOW TO ANNOTATE</b><br>
Put every event on its exact frame.<br>
<b>AWAY</b> = first frame where the head or eyes clearly START to leave the screen.<br>
<b>BACK</b> = first frame where the gaze is back on the screen.<br>
Eye-only glances count. Nodding, leaning back, touching the face or stretching while still looking at the screen are NOT events.<br><br>
1. Click <b>NEXT EVENT</b> to select an event.<br>
2. Step with <b>-1 / +1</b> (one frame) or <b>-10 / +10</b> to the exact frame, then click <b>MOVE EVENT HERE</b>.<br>
3. Missing event: go to its frame, click <b>ADD AWAY</b> or <b>ADD BACK</b>. Wrong event: select it, click <b>DELETE EVENT</b>.<br>
4. Wrong category: click CAT: TURN / PHONE / EYES.<br>
5. Events must alternate AWAY, BACK, AWAY, BACK.<br>
6. When all events are right, click <b>VERIFY + NEXT CLIP</b>.<br><br>
"free" clips start empty: press PLAY, and add AWAY and BACK around every look-away.<br><br>
Keys: a/d -1/+1, z/c -10/+10, n/p next/prev event, m move here, w/b add, x delete, space play.
</div></div>
<div id="info"></div><div id="sel"></div><div id="msg"></div>
<canvas id="tl" width="1100" height="46"></canvas>
<div style="font-size:13px;color:#bbb">Timeline (click to jump): red line = AWAY event, green line = BACK event, dark red = away period, grey bar = distractor, white = current frame</div>
<div class="row">
<button data-a="z">-10</button><button data-a="a">-1</button><button data-a="d">+1</button><button data-a="c">+10</button>
<button data-a=" ">PLAY / PAUSE</button><button data-a="p">PREV EVENT</button><button data-a="n">NEXT EVENT</button></div>
<div class="row"><button data-a="m">MOVE EVENT HERE</button><button data-a=",">NUDGE -1</button><button data-a=".">NUDGE +1</button>
<button data-a="w">ADD AWAY</button><button data-a="b">ADD BACK</button><button data-a="x">DELETE EVENT</button></div>
<div class="row"><button data-a="1">CAT: TURN</button><button data-a="2">CAT: PHONE</button><button data-a="3">CAT: EYES</button>
<button data-a="4">CAT: OTHER</button><button data-a="s">SAVE</button><button data-a="v">VERIFY + NEXT CLIP</button></div>
<script>
let clips=[],C=null,cur=0,sel=null,playing=false,timer=null;
const CATS={"1":"turn","2":"phone","3":"eyes","4":"other"};
const $=id=>document.getElementById(id);
function evs(){return C.labels.events.slice().sort((a,b)=>a.t-b.t)}
function frameOf(t){let lo=0,hi=C.n-1;while(lo<hi){let m=(lo+hi)>>1;if(C.t[m]<t-1e-9)lo=m+1;else hi=m}return lo}
function setFrame(e,f){e.frame=f;e.t=C.t[f];e.verified_edit=true}
function stateAt(f){let s=C.labels.initial||0;for(const e of evs()){if(e.t<=C.t[f])s=e.type=="away"?1:0}return s}
function msg(m){$("msg").textContent=m}
async function loadClips(){clips=await (await fetch("/api/clips")).json();const s=$("clipsel");s.innerHTML="";
 for(const c of clips){const o=document.createElement("option");o.value=c.id;o.textContent=`${c.id}  [${c.status}]`;s.appendChild(o)}
 const done=clips.filter(c=>c.status=="verified").length;$("progress").textContent=`${done}/${clips.length} clips verified`}
async function openClip(id){msg("loading "+id+" ...");C=await (await fetch("/api/clip/"+encodeURIComponent(id))).json();
 cur=0;sel=null;$("clipsel").value=id;msg(C.labels.meta&&C.labels.meta.free?"Free clip: press PLAY and add AWAY/BACK around every look-away.":"Click NEXT EVENT to start.");draw()}
function draw(){if(!C)return;$("img").src=`/frame/${encodeURIComponent(C.id)}/${cur}.jpg`;
 const s=stateAt(cur);$("state").textContent="LABEL HERE: "+(s?"AWAY":"ON-SCREEN");$("state").style.color=s?"#ff5050":"#50dc50";
 $("info").textContent=`CLIP ${C.id}   FRAME ${cur}/${C.n-1}   TIME ${C.t[cur].toFixed(2)}s   STATUS ${C.labels.status.toUpperCase()}   EVENTS ${C.labels.events.length}`;
 $("sel").textContent=sel?`SELECTED: ${sel.type.toUpperCase()} [${sel.cat||"?"}] at frame ${sel.frame} (${sel.t.toFixed(2)}s)`+(sel.cue?`   spoken cue: '${sel.cue}'`:""):"SELECTED: none";
 const cv=$("tl"),g=cv.getContext("2d"),W=cv.width,X=f=>10+(W-20)*f/Math.max(C.n-1,1);g.fillStyle="#1e1e1e";g.fillRect(0,0,W,46);
 g.fillStyle="#464646";g.fillRect(10,8,W-20,24);let st=C.labels.initial||0,last=0;
 for(const e of [...evs(),null]){const f=e?frameOf(e.t):C.n-1;if(st){g.fillStyle="#a03c3c";g.fillRect(X(last),8,X(f)-X(last),24)}if(e){st=e.type=="away"?1:0;last=f}}
 g.fillStyle="#999";for(const d of (C.labels.distractors||[]))g.fillRect(X(frameOf(d.start)),34,X(frameOf(d.end))-X(frameOf(d.start)),6);
 for(const e of evs()){g.strokeStyle=e.type=="away"?"#ff2020":"#20e020";g.lineWidth=e===sel?5:2;g.beginPath();g.moveTo(X(frameOf(e.t)),2);g.lineTo(X(frameOf(e.t)),38);g.stroke()}
 g.strokeStyle="#fff";g.lineWidth=2;g.beginPath();g.moveTo(X(cur),0);g.lineTo(X(cur),44);g.stroke()}
async function save(verify){const r=await (await fetch("/api/save/"+encodeURIComponent(C.id),{method:"POST",headers:{"Content-Type":"application/json"},
 body:JSON.stringify({events:C.labels.events,verify})})).json();msg(r.message);if(r.ok&&r.status)C.labels.status=r.status;await loadClips();$("clipsel").value=C.id;draw();return r.ok}
async function act(k){if(!C)return;const E=evs();
 if(k==" "){playing=!playing;if(playing)timer=setInterval(()=>{if(cur<C.n-1){cur++;draw()}else{playing=false;clearInterval(timer)}},43);else clearInterval(timer)}
 else if("adzc".includes(k)){cur=Math.min(C.n-1,Math.max(0,cur+{a:-1,d:1,z:-10,c:10}[k]))}
 else if(k=="n"||k=="p"){if(!E.length){msg("No events. Use ADD AWAY / ADD BACK.");return}const fs=E.map(e=>frameOf(e.t));let i;
  if(k=="n"){i=fs.findIndex(f=>f>cur);if(i<0)i=E.length-1}else{i=-1;fs.forEach((f,j)=>{if(f<cur)i=j});if(i<0)i=0}
  sel=E[i];cur=fs[i];msg(`Selected event ${i+1}/${E.length}. Step to the exact frame, then MOVE EVENT HERE.`)}
 else if(",.mx1234".includes(k)&&!sel){msg("Select an event first (NEXT EVENT / PREV EVENT).")}
 else if(k==","||k=="."){setFrame(sel,Math.min(C.n-1,Math.max(0,frameOf(sel.t)+(k=="."?1:-1))));cur=sel.frame}
 else if(k=="m"){setFrame(sel,cur);msg(`Moved ${sel.type.toUpperCase()} to frame ${cur}.`)}
 else if(k=="w"||k=="b"){const e={type:k=="w"?"away":"back",cat:"turn"};if(k=="b"){const pa=E.filter(x=>x.type=="away"&&x.t<=C.t[cur]);if(pa.length)e.cat=pa[pa.length-1].cat||"turn"}
  setFrame(e,cur);C.labels.events.push(e);sel=e;msg(`Added ${e.type.toUpperCase()} at frame ${cur}.`)}
 else if(k=="x"){C.labels.events.splice(C.labels.events.indexOf(sel),1);sel=null;msg("Deleted the selected event.")}
 else if(CATS[k]){sel.cat=CATS[k];msg("Category set to "+CATS[k]+".")}
 else if(k=="s"){await save(false)}
 else if(k=="v"){if(await save(true)){const nxt=clips.find(c=>c.status!="verified");if(nxt){await openClip(nxt.id);msg("Verified. Opened the next unverified clip: "+nxt.id)}else msg("ALL CLIPS VERIFIED. You are done.")}}
 draw()}
document.querySelectorAll("button").forEach(b=>b.onclick=()=>act(b.dataset.a));
document.addEventListener("keydown",e=>{if(e.target.tagName=="SELECT")return;const k=e.key==" "?" ":e.key.toLowerCase();if(" adzcnpm,.wbx1234sv".includes(k)){e.preventDefault();act(k)}});
$("tl").onclick=e=>{const r=$("tl").getBoundingClientRect(),x=(e.clientX-r.left)*$("tl").width/r.width;cur=Math.round(Math.min(1,Math.max(0,(x-10)/($("tl").width-20)))*(C.n-1));draw()};
$("clipsel").onchange=e=>openClip(e.target.value);
(async()=>{await loadClips();const first=clips.find(c=>c.status!="verified")||clips[0];if(first)openClip(first.id)})();
</script></body></html>"""


def main():
    global CLIPS_DIR
    ap = argparse.ArgumentParser()
    ap.add_argument("--clips", default="clips")
    ap.add_argument("--port", type=int, default=8765)
    args = ap.parse_args()
    CLIPS_DIR = args.clips
    srv = ThreadingHTTPServer(("127.0.0.1", args.port), H)
    print(f"Annotation tool: http://127.0.0.1:{args.port}   (Ctrl+C to stop)")
    srv.serve_forever()


if __name__ == "__main__":
    main()
