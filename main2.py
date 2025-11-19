"""
Flask web app that runs a simple Genetic Algorithm to optimize the word "MUNDELE".

- Single-file app. Run with: python mundele_flask_app.py
- Requires: Flask
    pip install flask

The server exposes a small JSON API that the frontend polls or uses to perform:
 - init/reset population
 - one-step generation (/api/step)
 - start/stop continuous run (/api/start, /api/pause)
 - read status (/api/status)

The HTML UI is embedded and served at '/'. It mirrors the behavior you asked: step-by-step control,
start/pause, speed control, population display and charting (client side).

This is intended for teaching/demo purposes.
"""

from flask import Flask, jsonify, request, render_template_string
import random
import threading
import time

app = Flask(__name__)

# -------------------- GA PARAMETERS & STATE --------------------
TARGET = "MUNDELE"
LETTERS = "ABCDEFGHIJKLMNOPQRSTUVWXYZ "

state = {
    'pop_size': 50,
    'mut_rate': 0.12,
    'generation': 0,
    'population': [],
    'history_best': [],
    'history_avg': [],
    'running': False,
    'speed_ms': 120,
}

run_thread = None
stop_event = threading.Event()
state_lock = threading.Lock()

# -------------------- GA FUNCTIONS --------------------

def random_ind():
    return ''.join(random.choice(LETTERS) for _ in range(len(TARGET)))


def fitness(ind):
    return sum(1 for i, c in enumerate(ind) if c == TARGET[i])


def crossover(p1, p2):
    point = random.randint(1, len(TARGET) - 1)
    return p1[:point] + p2[point:]


def mutate(ind):
    arr = list(ind)
    for i in range(len(arr)):
        if random.random() < state['mut_rate']:
            arr[i] = random.choice(LETTERS)
    return ''.join(arr)


def init_population(pop_size=None, mut_rate=None):
    with state_lock:
        if pop_size is not None:
            state['pop_size'] = int(pop_size)
        if mut_rate is not None:
            state['mut_rate'] = float(mut_rate)
        state['generation'] = 0
        state['population'] = [random_ind() for _ in range(state['pop_size'])]
        state['history_best'] = []
        state['history_avg'] = []


def step_generation():
    with state_lock:
        pop = state['population']
        scored = [{'ind': ind, 'fit': fitness(ind)} for ind in pop]
        scored.sort(key=lambda x: x['fit'], reverse=True)

        best = scored[0]
        avg = sum(x['fit'] for x in scored) / len(scored)

        state['history_best'].append(best['fit'])
        state['history_avg'].append(avg)

        state['generation'] += 1

        # If solved, do nothing else
        if best['fit'] == len(TARGET):
            return {
                'solved': True,
                'best': best['ind'],
                'best_fit': best['fit']
            }

        # Roulette selection
        total = sum(x['fit'] for x in scored)
        if total == 0:
            parents = [x['ind'] for x in scored]
        else:
            weights = [x['fit'] for x in scored]
            inds = [x['ind'] for x in scored]
            cum = []
            c = 0
            for w in weights:
                c += w
                cum.append(c)
            parents = []
            for _ in range(state['pop_size']):
                r = random.random() * c
                # binary search-like
                lo = 0
                hi = len(cum) - 1
                while lo < hi:
                    mid = (lo + hi) // 2
                    if cum[mid] >= r:
                        hi = mid
                    else:
                        lo = mid + 1
                parents.append(inds[lo])

        # Reproduction
        new_pop = []
        for _ in range(state['pop_size']):
            p1 = random.choice(parents)
            p2 = random.choice(parents)
            child = crossover(p1, p2)
            child = mutate(child)
            new_pop.append(child)

        state['population'] = new_pop

        return {
            'solved': False,
            'best': best['ind'],
            'best_fit': best['fit']
        }

# -------------------- RUN THREAD --------------------

def run_loop():
    stop_event.clear()
    while not stop_event.is_set():
        res = step_generation()
        if res.get('solved'):
            with state_lock:
                state['running'] = False
            break
        # Sleep according to speed (ms)
        with state_lock:
            sp = state.get('speed_ms', 120) / 1000.0
        time.sleep(max(0.005, sp))

# -------------------- FLASK ENDPOINTS --------------------

@app.route('/')
def index():
    # Embedded HTML/JS UI that talks to the JSON API endpoints below
    return render_template_string(INDEX_HTML, target=TARGET)


@app.route('/api/init', methods=['POST'])
def api_init():
    data = request.get_json() or {}
    pop = data.get('pop_size')
    mut = data.get('mut_rate')
    init_population(pop_size=pop, mut_rate=mut)
    return jsonify({'ok': True})


@app.route('/api/step', methods=['POST'])
def api_step():
    res = step_generation()
    return jsonify(res)


@app.route('/api/start', methods=['POST'])
def api_start():
    global run_thread
    with state_lock:
        if state['running']:
            return jsonify({'ok': True, 'running': True})
        # update any params
        data = request.get_json() or {}
        state['speed_ms'] = int(data.get('speed_ms', state['speed_ms']))
        state['pop_size'] = int(data.get('pop_size', state['pop_size']))
        state['mut_rate'] = float(data.get('mut_rate', state['mut_rate']))
        state['running'] = True

    stop_event.clear()
    run_thread = threading.Thread(target=run_loop, daemon=True)
    run_thread.start()
    return jsonify({'ok': True, 'running': True})


@app.route('/api/pause', methods=['POST'])
def api_pause():
    with state_lock:
        state['running'] = False
    stop_event.set()
    return jsonify({'ok': True})


@app.route('/api/status')
def api_status():
    with state_lock:
        # compute simple summary
        pop = state['population']
        scored = [{'ind': ind, 'fit': fitness(ind)} for ind in pop]
        scored.sort(key=lambda x: x['fit'], reverse=True)
        best = scored[0] if scored else {'ind': '', 'fit': 0}
        avg = sum(x['fit'] for x in scored) / len(scored) if scored else 0
        top = scored[:12]
        return jsonify({
            'generation': state['generation'],
            'best': best['ind'],
            'best_fit': best['fit'],
            'avg_fit': avg,
            'population_size': state['pop_size'],
            'history_best': state['history_best'][-300:],
            'history_avg': state['history_avg'][-300:],
            'top': top,
            'running': state['running']
        })


@app.route('/api/reset', methods=['POST'])
def api_reset():
    data = request.get_json() or {}
    pop = data.get('pop_size')
    mut = data.get('mut_rate')
    init_population(pop_size=pop, mut_rate=mut)
    return jsonify({'ok': True})


# -------------------- EMBEDDED FRONTEND (HTML + JS) --------------------

INDEX_HTML = r"""
<!doctype html>
<html lang="fr">
<head>
  <meta charset="utf-8" />
  <meta name="viewport" content="width=device-width,initial-scale=1" />
  <title>GA MUNDELE - Flask</title>
  <style>
    body{font-family:Inter,Arial;background:#0b1220;color:#e6eef8;padding:18px}
    .wrap{max-width:1100px;margin:0 auto;display:flex;gap:16px}
    .panel{background:#081226;padding:14px;border-radius:8px;flex:1}
    .controls{display:flex;gap:8px;align-items:center;margin-bottom:8px}
    button{padding:8px 12px;border-radius:6px;border:none;cursor:pointer}
    button.primary{background:#f59e0b}
    .mono{font-family:monospace;font-weight:700}
    #chart{width:100%;height:260px;background:#071827;border-radius:8px}
    .pop-list{max-height:220px;overflow:auto;margin-top:8px}
    .ind{display:flex;justify-content:space-between;padding:6px;border-bottom:1px solid rgba(255,255,255,0.02)}
    .small{color:rgba(230,238,248,0.7);font-size:13px}
  </style>
</head>
<body>
  <h2>Algorithme Génétique — MUNDELE (Flask)</h2>
  <div class="wrap">
    <div class="panel" style="flex-basis:360px">
      <div><strong>Phrase cible:</strong> <span class="mono">{{ target }}</span></div>
      <div class="controls">
        <button id="startBtn" class="primary">Démarrer</button>
        <button id="pauseBtn">Pause</button>
        <button id="stepBtn">Pas à pas</button>
        <button id="resetBtn">Réinitialiser</button>
      </div>

      <div style="display:flex;gap:8px;margin-bottom:8px">
        <div style="flex:1">
          <label>Population</label>
          <input id="popInput" type="number" min="10" max="500" value="50" style="width:100%" />
        </div>
        <div style="width:120px">
          <label>Mutation</label>
          <input id="mutInput" type="number" step="0.01" min="0" max="0.5" value="0.12" style="width:100%" />
        </div>
      </div>
      <div style="margin-bottom:8px">
        <label>Vitesse (ms)</label>
        <input id="speedInput" type="range" min="10" max="1000" value="120" style="width:100%" />
        <div class="small">Valeur: <span id="speedVal">120</span> ms</div>
      </div>

      <div style="margin-top:8px">
        <div><strong>Génération:</strong> <span id="gen">0</span></div>
        <div><strong>Meilleur:</strong> <span id="best" class="mono">-</span> <small id="bestfit" class="small">0/7</small></div>
      </div>

      <h4>Top population</h4>
      <div class="pop-list" id="popList"></div>

    </div>
    <div class="panel">
      <div id="chart"></div>
      <canvas id="canvas" width="800" height="260" style="display:block;margin-top:8px"></canvas>
    </div>
  </div>

  <script>
    const API = {
      init: '/api/init',
      step: '/api/step',
      start: '/api/start',
      pause: '/api/pause',
      status: '/api/status',
      reset: '/api/reset'
    };

    const startBtn = document.getElementById('startBtn');
    const pauseBtn = document.getElementById('pauseBtn');
    const stepBtn = document.getElementById('stepBtn');
    const resetBtn = document.getElementById('resetBtn');
    const popInput = document.getElementById('popInput');
    const mutInput = document.getElementById('mutInput');
    const speedInput = document.getElementById('speedInput');
    const speedVal = document.getElementById('speedVal');
    const genEl = document.getElementById('gen');
    const bestEl = document.getElementById('best');
    const bestfitEl = document.getElementById('bestfit');
    const popList = document.getElementById('popList');
    const canvas = document.getElementById('canvas');
    const ctx = canvas.getContext('2d');

    let polling = null;

    function applySettings(){
      fetch(API.init, {method:'POST', headers:{'Content-Type':'application/json'}, body:JSON.stringify({pop_size:parseInt(popInput.value), mut_rate:parseFloat(mutInput.value)})});
    }

    startBtn.addEventListener('click', async ()=>{
      const body = { pop_size: parseInt(popInput.value), mut_rate: parseFloat(mutInput.value), speed_ms: parseInt(speedInput.value) };
      await fetch(API.start, {method:'POST', headers:{'Content-Type':'application/json'}, body:JSON.stringify(body)});
      startPolling();
    });

    pauseBtn.addEventListener('click', async ()=>{
      await fetch(API.pause, {method:'POST'});
      stopPolling();
    });

    stepBtn.addEventListener('click', async ()=>{
      await fetch(API.step, {method:'POST'}).then(r=>r.json()).then(res=>{ updateStatusFromRes(res); });
    });

    resetBtn.addEventListener('click', async ()=>{
      await fetch(API.reset, {method:'POST', headers:{'Content-Type':'application/json'}, body:JSON.stringify({pop_size:parseInt(popInput.value), mut_rate:parseFloat(mutInput.value)})});
      await fetchStatus();
    });

    speedInput.addEventListener('input', ()=>{ speedVal.textContent = speedInput.value; });

    function startPolling(){
      if (polling) return;
      polling = setInterval(fetchStatus, 200);
    }
    function stopPolling(){ if (polling){ clearInterval(polling); polling = null; } }

    async function fetchStatus(){
      const r = await fetch(API.status);
      const j = await r.json();
      // update UI
      genEl.textContent = j.generation;
      bestEl.textContent = j.best;
      bestfitEl.textContent = j.best_fit + '/'+ {{ target|length }};
      renderPop(j.top);
      drawChart(j.history_best, j.history_avg);
      if (!j.running) stopPolling();
    }

    function updateStatusFromRes(res){
      if (!res) return;
      // when performing a single step we get {solved,best,best_fit}
      if (res.best) bestEl.textContent = res.best;
      if (typeof res.best_fit !== 'undefined') bestfitEl.textContent = res.best_fit + '/'+ {{ target|length }};
      fetchStatus();
    }

    function renderPop(list){
      popList.innerHTML = '';
      list.forEach(it=>{
        const d = document.createElement('div'); d.className='ind';
        d.innerHTML = '<div class="mono">'+it.ind+'</div><div>'+it.fit+'</div>';
        popList.appendChild(d);
      });
    }

    function drawChart(bestArr, avgArr){
      bestArr = bestArr || [];
      avgArr = avgArr || [];
      const W = canvas.width; const H = canvas.height;
      ctx.clearRect(0,0,W,H);
      ctx.fillStyle = '#071827'; ctx.fillRect(0,0,W,H);
      // draw best
      ctx.strokeStyle = '#f59e0b'; ctx.lineWidth=2; ctx.beginPath();
      for (let i=0;i<bestArr.length;i++){
        const x = (i/(Math.max(1,bestArr.length-1)))*(W-40)+20;
        const y = H - (bestArr[i]/{{ target|length }})*(H-40)-20;
        if (i===0) ctx.moveTo(x,y); else ctx.lineTo(x,y);
      }
      ctx.stroke();
      // draw avg
      ctx.strokeStyle = '#60a5fa'; ctx.lineWidth=2; ctx.beginPath();
      for (let i=0;i<avgArr.length;i++){
        const x = (i/(Math.max(1,avgArr.length-1)))*(W-40)+20;
        const y = H - (avgArr[i]/{{ target|length }})*(H-40)-20;
        if (i===0) ctx.moveTo(x,y); else ctx.lineTo(x,y);
      }
      ctx.stroke();
    }

    // initialize UI with a reset
    (async ()=>{ await fetch(API.reset, {method:'POST', headers:{'Content-Type':'application/json'}, body:JSON.stringify({pop_size:parseInt(popInput.value), mut_rate:parseFloat(mutInput.value)})}); await fetchStatus(); })();
  </script>
</body>
</html>
"""

# -------------------- RUN SERVER --------------------

if __name__ == '__main__':
    # init population
    init_population()
    print('Starting Flask server on http://127.0.0.1:5000')
    app.run(debug=True)
