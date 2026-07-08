"""
STEP 4 - Real-Time Dashboard
==============================
Run this AFTER step1, step2, step3 are already done.

It reads the results.json that step2 already saved,
so NO retraining happens. Opens your browser instantly.

Run: python step4_realtime_dashboard.py
Then open: http://localhost:5050
Press Ctrl+C to stop.

Install flask first (one time):
    pip install flask
"""

import json
import numpy as np
import threading
import time
import webbrowser
import warnings
warnings.filterwarnings("ignore")

from flask import Flask, jsonify, request

# ─────────────────────────────────────────────────────
#  Load results that step2 already saved
# ─────────────────────────────────────────────────────
print("=" * 52)
print("  EV Battery Real-Time Dashboard  (Step 4)")
print("=" * 52)
print("\nLoading results from outputs/results.json ...")

try:
    with open("outputs/results.json") as f:
        R = json.load(f)
except FileNotFoundError:
    print("\nERROR: outputs/results.json not found!")
    print("Please run step2_train_model.py first, then come back.")
    exit(1)

cell_scores = np.array(R["cell_scores"])   # anomaly score per cell
mse_list    = np.array(R["mse_per_cell"])  # MSE per cell
fence       = R["fence"]                   # Boxplot threshold
faulty_cells= R["faulty_cells"]            # e.g. [8, 33, 51, 70, 86]
mean_mre    = R["mean_mre_pct"]
mean_mse    = R["mean_mse"]
y_te        = np.array(R["y_test"])        # actual voltages from test set
y_pred      = np.array(R["y_pred"])        # GBDT predicted voltages

NUM_CELLS   = len(cell_scores)
NUM_FRAMES  = len(y_te)

print(f"  Cells           : {NUM_CELLS}")
print(f"  Test frames     : {NUM_FRAMES}")
print(f"  Mean MRE        : {mean_mre:.3f}%")
print(f"  Fence threshold : {fence:.6f}")
print(f"  Detected faults : {faulty_cells}")

# ─────────────────────────────────────────────────────
#  Live simulation state  (browser polls this)
# ─────────────────────────────────────────────────────
sim = {
    "tick"      : 0,
    "sim_time"  : 0,
    "frame"     : 0,       # which row of y_te / y_pred we are showing
    "running"   : True,
    "speed"     : 1,
    "soc"       : 80.0,
    "current_A" : -14.0,
    "temperature": 27.0,
    "speed_kmh" : 60.0,
    "cell_voltages" : y_te[0].tolist(),
    "cell_predicted": y_pred[0].tolist(),
    "cell_scores"   : cell_scores.tolist(),
    "cell_mse"      : mse_list.tolist(),
    "fence"         : float(fence),
    "mean_mre"      : float(mean_mre),
    "mean_mse"      : float(mean_mse),
    "faulty_cells"  : faulty_cells,
    "alerts"        : [
        {"level":"INFO","msg":"System online — loaded trained GBDT model","time":"T+0s"},
        {"level":"INFO","msg":f"Model MRE: {mean_mre:.3f}%  |  Monitoring {NUM_CELLS} cells","time":"T+0s"},
    ],
}

# ─────────────────────────────────────────────────────
#  Background thread: advances simulation tick
# ─────────────────────────────────────────────────────
ALERTS_SCHEDULE = {
    20: ("WARNING",  f"iForest score rising — Cells {faulty_cells[:2]} approaching fence"),
    35: ("CRITICAL", f"Boxplot fence exceeded — Cells {faulty_cells[:3]} flagged FAULT"),
    50: ("WARNING",  f"Moderate anomaly — Cells {faulty_cells[3:]} trending above normal"),
    70: ("CRITICAL", f"Cell {faulty_cells[0]} deviation critical — recommend reduce load"),
    90: ("INFO",     f"iForest re-scan: {len(faulty_cells)} faults confirmed, {NUM_CELLS-len(faulty_cells)} normal"),
}

def simulation_loop():
    while True:
        if not sim["running"]:
            time.sleep(0.2)
            continue

        t   = sim["tick"]
        frm = sim["frame"] % NUM_FRAMES   # loop through test frames

        # Vehicle state (smoothly varying)
        sim["soc"]         = max(10.0, 80.0 - t * 0.12 + np.sin(t * 0.25) * 1.5)
        sim["current_A"]   = round(-14.0 + np.sin(t * 0.2) * 8 + (np.random.rand()-0.5)*2, 2)
        sim["temperature"] = round(27.0 + np.sin(t * 0.1) * 2 + min(t * 0.035, 14), 2)
        sim["speed_kmh"]   = round(max(0.0, 58.0 + np.sin(t * 0.15)*28 + (np.random.rand()-0.5)*4), 1)

        # Use REAL voltages from the trained model's test set
        sim["cell_voltages"]  = [round(float(v), 4) for v in y_te[frm]]
        sim["cell_predicted"] = [round(float(v), 4) for v in y_pred[frm]]

        sim["sim_time"] += 10
        sim["tick"]     += 1
        sim["frame"]     = frm + 1

        # Timed alerts
        if t in ALERTS_SCHEDULE:
            level, msg = ALERTS_SCHEDULE[t]
            sim["alerts"].insert(0, {"level": level, "msg": msg, "time": f"T+{sim['sim_time']}s"})
            if len(sim["alerts"]) > 25:
                sim["alerts"].pop()

        time.sleep(1.0 / max(1, sim["speed"]))

# ─────────────────────────────────────────────────────
#  Flask app
# ─────────────────────────────────────────────────────
app = Flask(__name__)

HTML = r"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="UTF-8">
<title>EV Battery Management System</title>
<script src="https://cdn.jsdelivr.net/npm/chart.js@4.4.1/dist/chart.umd.min.js"></script>
<style>
*{box-sizing:border-box;margin:0;padding:0}
body{font-family:'Segoe UI',Arial,sans-serif;background:#0f1117;color:#e2e8f0;font-size:14px}
.hdr{background:#1a1d2e;border-bottom:1px solid #2d3748;padding:12px 24px;display:flex;align-items:center;justify-content:space-between}
.hdr-l{display:flex;align-items:center;gap:12px}
.pulse{width:10px;height:10px;border-radius:50%;background:#22c55e;animation:pulse 1.4s infinite}
@keyframes pulse{0%,100%{opacity:1;transform:scale(1)}50%{opacity:.4;transform:scale(.85)}}
.hdr h1{font-size:18px;font-weight:600;color:#f1f5f9}
.hdr p{font-size:12px;color:#64748b;margin-top:2px}
.sys-badge{padding:4px 12px;border-radius:20px;font-size:12px;font-weight:600}
.b-ok{background:#14532d;color:#4ade80}
.b-warn{background:#78350f;color:#fbbf24}
.b-crit{background:#7f1d1d;color:#f87171;animation:pulse .8s infinite}

.metrics{display:grid;grid-template-columns:repeat(5,1fr);gap:12px;padding:16px 24px;background:#1a1d2e;border-bottom:1px solid #2d3748}
.mc{background:#0f1117;border:1px solid #2d3748;border-radius:8px;padding:12px 16px}
.mc label{font-size:11px;color:#64748b;text-transform:uppercase;letter-spacing:.06em;display:block;margin-bottom:6px}
.mc .val{font-size:26px;font-weight:700;line-height:1}
.mc .unit{font-size:11px;color:#64748b;margin-top:4px}
.c-ok{color:#4ade80}.c-warn{color:#fbbf24}.c-crit{color:#f87171}.c-blue{color:#60a5fa}.c-white{color:#f1f5f9}

.main{display:grid;grid-template-columns:1fr 320px;height:calc(100vh - 180px);overflow:hidden}
.left{padding:16px 24px;overflow-y:auto}
.stitle{font-size:11px;font-weight:600;color:#64748b;text-transform:uppercase;letter-spacing:.06em;margin-bottom:10px;margin-top:14px}
.stitle:first-child{margin-top:0}

.cell-grid{display:grid;grid-template-columns:repeat(16,1fr);gap:4px;margin-bottom:6px}
.cb{aspect-ratio:1;border-radius:3px;cursor:pointer;border:2px solid transparent;transition:transform .12s;position:relative}
.cb:hover{transform:scale(1.5);z-index:5}
.cb.sel{border-color:#3b82f6!important}
.c-cell-ok{background:#166534}
.c-cell-warn{background:#92400e}
.c-cell-fault{background:#991b1b}
.c-cell-crit{background:#dc2626;animation:fl .5s ease infinite}
@keyframes fl{0%,100%{opacity:1}50%{opacity:.3}}

.leg{display:flex;gap:16px;margin-bottom:10px}
.li{display:flex;align-items:center;gap:5px;font-size:11px;color:#94a3b8}
.ld{width:10px;height:10px;border-radius:2px}

.chart-wrap{position:relative;height:200px;width:100%;margin-bottom:6px}

.alert-log{background:#0f1117;border:1px solid #2d3748;border-radius:8px;max-height:160px;overflow-y:auto}
.ar{display:flex;align-items:flex-start;gap:10px;padding:8px 12px;border-bottom:1px solid #1e293b;font-size:12px}
.ar:last-child{border:none}
.ab{font-size:10px;font-weight:700;padding:2px 6px;border-radius:4px;white-space:nowrap}
.ab-crit{background:#7f1d1d;color:#fca5a5}
.ab-warn{background:#78350f;color:#fde68a}
.ab-info{background:#1e3a5f;color:#93c5fd}
.am{color:#cbd5e1;flex:1}
.at{color:#475569;font-size:11px;white-space:nowrap}

.right{background:#1a1d2e;border-left:1px solid #2d3748;padding:16px;overflow-y:auto}
.dc{background:#0f1117;border:1px solid #2d3748;border-radius:8px;padding:14px;margin-bottom:12px}
.dc h3{font-size:13px;font-weight:600;color:#e2e8f0;margin-bottom:10px}
.dr{display:flex;justify-content:space-between;align-items:center;padding:5px 0;border-bottom:1px solid #1e293b;font-size:12px}
.dr:last-child{border:none}
.dk{color:#64748b}.dv{font-weight:600}
.dv-ok{color:#4ade80}.dv-warn{color:#fbbf24}.dv-crit{color:#f87171}

.fl-row{display:flex;align-items:center;justify-content:space-between;padding:6px 10px;border-radius:6px;margin-bottom:4px;font-size:12px}
.fl-crit{background:#450a0a;border:1px solid #991b1b}
.fl-warn{background:#431407;border:1px solid #7c2d12}
.fl-name-c{color:#fca5a5;font-weight:600}
.fl-name-w{color:#fde68a;font-weight:600}
.fl-sc{color:#94a3b8;font-size:11px}

.controls{background:#1a1d2e;border-top:1px solid #2d3748;padding:10px 24px;display:flex;align-items:center;gap:10px;flex-wrap:wrap}
.btn{padding:6px 16px;border-radius:6px;border:1px solid #4b5563;background:transparent;color:#d1d5db;cursor:pointer;font-size:13px}
.btn:hover{background:#374151}
.btn.on{background:#1d4ed8;border-color:#1d4ed8;color:#fff}
.btn.red{background:#7f1d1d;border-color:#991b1b;color:#fca5a5}
.cl{font-size:12px;color:#64748b}
.sw{display:flex;align-items:center;gap:8px;margin-left:auto}
input[type=range]{accent-color:#3b82f6;width:90px}
</style>
</head>
<body>

<div class="hdr">
  <div class="hdr-l">
    <div class="pulse" id="dot"></div>
    <div>
      <h1>EV Battery Management System</h1>
      <p>Modified GBDT + Isolation Forest + Boxplot &nbsp;|&nbsp; 96-Cell Real-Time Monitor</p>
    </div>
  </div>
  <div style="display:flex;align-items:center;gap:10px">
    <span id="badge" class="sys-badge b-ok">System Normal</span>
    <span style="font-size:12px;color:#64748b" id="tlbl">T+0s</span>
  </div>
</div>

<div class="metrics">
  <div class="mc"><label>State of Charge</label><div class="val c-ok" id="mSoc">80.0</div><div class="unit">%</div></div>
  <div class="mc"><label>Pack Current</label><div class="val c-blue" id="mCur">-14.0</div><div class="unit">A (neg=charging)</div></div>
  <div class="mc"><label>Temperature</label><div class="val c-ok" id="mTemp">27.0</div><div class="unit">°C</div></div>
  <div class="mc"><label>Speed</label><div class="val c-white" id="mSpd">60.0</div><div class="unit">km/h</div></div>
  <div class="mc"><label>Faults Detected</label><div class="val c-ok" id="mFlt">0</div><div class="unit">cells flagged</div></div>
</div>

<div class="main">
<div class="left">
  <div class="stitle">Battery Pack — 96 Cells &nbsp;<span style="font-weight:400;font-size:11px">(click any cell to inspect)</span></div>
  <div class="leg">
    <div class="li"><div class="ld" style="background:#166534"></div>Normal</div>
    <div class="li"><div class="ld" style="background:#92400e"></div>Warning</div>
    <div class="li"><div class="ld" style="background:#991b1b"></div>Fault</div>
    <div class="li"><div class="ld" style="background:#dc2626"></div>Critical</div>
  </div>
  <div class="cell-grid" id="grid"></div>

  <div class="stitle">Live Voltage — Cell <span id="cname">?</span> &nbsp;<span style="font-weight:400">(actual vs GBDT predicted)</span></div>
  <div class="chart-wrap"><canvas id="vc"></canvas></div>

  <div class="stitle">System Alert Log</div>
  <div class="alert-log" id="alog"></div>
</div>

<div class="right">
  <div class="stitle" style="margin-top:0">Cell Inspector</div>
  <div class="dc"><h3 id="dtitle">Select a cell</h3><div id="dbody"></div></div>
  <div class="stitle">Detected Faults</div>
  <div id="flist"></div>
</div>
</div>

<div class="controls">
  <span class="cl">Simulation:</span>
  <button class="btn on" id="bPlay" onclick="togglePlay()">Pause</button>
  <button class="btn" onclick="doReset()">Reset</button>
  <button class="btn red" onclick="doInject()">Inject Fault</button>
  <div class="sw">
    <span class="cl">Speed:</span>
    <input type="range" min="1" max="5" value="1" oninput="doSpeed(this.value)">
    <span style="font-size:12px;color:#94a3b8" id="slbl">1x</span>
  </div>
</div>

<script>
let selCell = 0;
let playing = true;
let vAct=[], vPred=[], vLbl=[];
const MAX=50;
let chart;

// Build grid
const grid = document.getElementById('grid');
for(let i=0;i<96;i++){
  const d=document.createElement('div');
  d.className='cb c-cell-ok'; d.id='cb'+i; d.title='Cell '+(i+1);
  d.onclick=()=>pickCell(i);
  grid.appendChild(d);
}

function pickCell(i){
  selCell=i;
  vAct=[];vPred=[];vLbl=[];
  if(chart){chart.data.labels=[];chart.data.datasets[0].data=[];chart.data.datasets[1].data=[];chart.update();}
  document.getElementById('cname').textContent=i+1;
  document.querySelectorAll('.cb').forEach(e=>e.classList.remove('sel'));
  document.getElementById('cb'+i).classList.add('sel');
}
pickCell(0);

function cellCls(sc,fence,tick){
  if(sc>fence*3&&tick>40) return 'c-cell-crit';
  if(sc>fence&&tick>20)   return 'c-cell-fault';
  if(sc>fence*.7&&tick>35)return 'c-cell-warn';
  return 'c-cell-ok';
}

function initChart(){
  chart=new Chart(document.getElementById('vc').getContext('2d'),{
    type:'line',
    data:{labels:[],datasets:[
      {label:'Actual (V)',data:[],borderColor:'#60a5fa',borderWidth:2,pointRadius:0,tension:.3},
      {label:'GBDT Predicted (V)',data:[],borderColor:'#4ade80',borderWidth:1.5,borderDash:[5,4],pointRadius:0,tension:.3}
    ]},
    options:{responsive:true,maintainAspectRatio:false,animation:false,
      plugins:{legend:{labels:{color:'#94a3b8',font:{size:11},boxWidth:20}}},
      scales:{
        x:{ticks:{color:'#64748b',font:{size:10},maxTicksLimit:8},grid:{color:'#1e293b'}},
        y:{ticks:{color:'#64748b',font:{size:10}},grid:{color:'#1e293b'}}
      }
    }
  });
}

async function poll(){
  try{
    const d=await(await fetch('/data')).json();

    // metrics
    document.getElementById('mSoc').textContent=d.soc.toFixed(1);
    document.getElementById('mCur').textContent=d.current_A.toFixed(1);
    document.getElementById('mTemp').textContent=d.temperature.toFixed(1);
    document.getElementById('mSpd').textContent=d.speed_kmh.toFixed(1);
    document.getElementById('tlbl').textContent='T+'+d.sim_time+'s';
    const tEl=document.getElementById('mTemp');
    tEl.className='val '+(d.temperature>45?'c-crit':d.temperature>38?'c-warn':'c-ok');

    // grid
    const fence=d.fence, tick=d.tick, scores=d.cell_scores;
    let nFault=0;
    for(let i=0;i<96;i++){
      const el=document.getElementById('cb'+i);
      if(!el)continue;
      const cls=cellCls(scores[i],fence,tick);
      el.className='cb '+cls+(i===selCell?' sel':'');
      if(cls!=='c-cell-ok')nFault++;
    }

    // fault count badge
    document.getElementById('mFlt').textContent=nFault;
    document.getElementById('mFlt').className='val '+(nFault>3?'c-crit':nFault>0?'c-warn':'c-ok');

    // system badge
    const badge=document.getElementById('badge'),dot=document.getElementById('dot');
    if(nFault>3){badge.className='sys-badge b-crit';badge.textContent='Critical Fault';dot.style.background='#dc2626';}
    else if(nFault>0){badge.className='sys-badge b-warn';badge.textContent='Fault Detected';dot.style.background='#f59e0b';}
    else{badge.className='sys-badge b-ok';badge.textContent='System Normal';dot.style.background='#22c55e';}

    // chart
    const av=d.cell_voltages[selCell], pv=d.cell_predicted[selCell];
    const lbl='T+'+d.sim_time+'s';
    vLbl.push(lbl);vAct.push(av);vPred.push(pv);
    if(vLbl.length>MAX){vLbl.shift();vAct.shift();vPred.shift();}
    chart.data.labels=[...vLbl];
    chart.data.datasets[0].data=[...vAct];
    chart.data.datasets[1].data=[...vPred];
    chart.update('none');

    // detail panel
    const sc=scores[selCell],mse=d.cell_mse[selCell];
    const err=Math.abs(av-pv)/(Math.abs(av)+1e-9)*100;
    const isFault=sc>fence;
    const stTxt=sc>fence*3?'CRITICAL':sc>fence?'FAULT':sc>fence*.7?'WARNING':'Normal';
    const stCls=sc>fence*3?'dv-crit':sc>fence?'dv-crit':sc>fence*.7?'dv-warn':'dv-ok';
    document.getElementById('dtitle').textContent='Cell #'+(selCell+1)+' — Live Data';
    document.getElementById('dbody').innerHTML=`
      <div class="dr"><span class="dk">Status</span><span class="dv ${stCls}">${stTxt}</span></div>
      <div class="dr"><span class="dk">Actual voltage</span><span class="dv">${av.toFixed(4)} V</span></div>
      <div class="dr"><span class="dk">GBDT predicted</span><span class="dv">${pv.toFixed(4)} V</span></div>
      <div class="dr"><span class="dk">Prediction error</span><span class="dv ${err>.3?'dv-crit':err>.1?'dv-warn':'dv-ok'}">${err.toFixed(3)}%</span></div>
      <div class="dr"><span class="dk">Anomaly score</span><span class="dv ${isFault?'dv-crit':''}">${(sc*1000).toFixed(3)}</span></div>
      <div class="dr"><span class="dk">Fence threshold</span><span class="dv">${(fence*1000).toFixed(3)}</span></div>
      <div class="dr"><span class="dk">Cell MSE</span><span class="dv">${mse.toFixed(6)}</span></div>
      <div class="dr"><span class="dk">iForest flag</span><span class="dv ${isFault?'dv-crit':'dv-ok'}">${isFault?'ANOMALOUS':'Normal'}</span></div>`;

    // fault list
    const fl=document.getElementById('flist');
    const faults=[];
    for(let i=0;i<96;i++){if(scores[i]>fence&&tick>20)faults.push({i,sc:scores[i],sev:scores[i]>fence*2});}
    fl.innerHTML=faults.length?faults.map(f=>`
      <div class="fl-row ${f.sev?'fl-crit':'fl-warn'}">
        <span class="${f.sev?'fl-name-c':'fl-name-w'}">Cell ${f.i+1} &nbsp;${f.sev?'CRITICAL':'WARNING'}</span>
        <span class="fl-sc">score:${(f.sc*1000).toFixed(2)}</span>
      </div>`).join(''):'<div style="font-size:12px;color:#475569;padding:4px 0">No faults yet</div>';

    // alerts
    const al=document.getElementById('alog');
    al.innerHTML=(d.alerts||[]).map(a=>`
      <div class="ar">
        <span class="ab ${a.level==='CRITICAL'?'ab-crit':a.level==='WARNING'?'ab-warn':'ab-info'}">${a.level}</span>
        <span class="am">${a.msg}</span>
        <span class="at">${a.time}</span>
      </div>`).join('');

  }catch(e){}
}

function ctrl(body){fetch('/control',{method:'POST',headers:{'Content-Type':'application/json'},body:JSON.stringify(body)});}
function togglePlay(){playing=!playing;ctrl({action:playing?'play':'pause'});const b=document.getElementById('bPlay');b.textContent=playing?'Pause':'Play';b.className='btn'+(playing?' on':'');}
function doReset(){vAct=[];vPred=[];vLbl=[];if(chart){chart.data.labels=[];chart.data.datasets[0].data=[];chart.data.datasets[1].data=[];chart.update();}ctrl({action:'reset'});}
function doInject(){ctrl({action:'inject'});}
function doSpeed(v){document.getElementById('slbl').textContent=v+'x';ctrl({action:'speed',value:parseInt(v)});}

initChart();
pickCell(0);
setInterval(poll,800);
</script>
</body>
</html>"""

@app.route("/")
def index():
    return HTML

@app.route("/data")
def data():
    return jsonify(sim)

@app.route("/control", methods=["POST"])
def control():
    body = request.get_json()
    action = body.get("action","")
    if action == "pause":
        sim["running"] = False
    elif action == "play":
        sim["running"] = True
    elif action == "reset":
        sim.update({"tick":0,"sim_time":0,"frame":0,"running":True,"alerts":[
            {"level":"INFO","msg":"System reset — all cells nominal","time":"T+0s"}]})
    elif action == "inject":
        rc = int(np.random.randint(0, NUM_CELLS))
        boosted = cell_scores.copy(); boosted[rc] *= 6
        sim["cell_scores"] = [float(x) for x in boosted]
        sim["alerts"].insert(0,{"level":"CRITICAL","msg":f"Manual fault injected — Cell {rc+1} flagged by iForest","time":f"T+{sim['sim_time']}s"})
    elif action == "speed":
        sim["speed"] = int(body.get("value",1))
    return jsonify({"ok":True})

# ─────────────────────────────────────────────────────
#  Start everything
# ─────────────────────────────────────────────────────
threading.Thread(target=simulation_loop, daemon=True).start()

PORT = 5050
print(f"\n{'='*52}")
print(f"  Dashboard → http://localhost:{PORT}")
print(f"  Browser will open automatically in 2 seconds.")
print(f"  Press Ctrl+C here to stop.")
print(f"{'='*52}\n")

threading.Thread(target=lambda: (time.sleep(2), webbrowser.open(f"http://localhost:{PORT}")), daemon=True).start()
app.run(host="0.0.0.0", port=PORT, debug=False, use_reloader=False)
