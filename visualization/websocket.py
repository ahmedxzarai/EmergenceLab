"""EmergenceLab v8 Flask-SocketIO dashboard and bounded public controls."""
import json
import math
import os
import time

from flask import Flask, jsonify, render_template, request
from flask_socketio import SocketIO

from simulation.agents import ADVERSARY_STRATEGIES, AGENT_MODES
from simulation.model import INFERENCE_MODES, TOPOLOGIES

app = Flask(__name__, template_folder="templates")

_cors = os.getenv("CORS_ORIGINS", "*").strip()
_cors_origins = "*" if _cors == "*" else [x.strip() for x in _cors.split(",") if x.strip()]
socketio = SocketIO(app, cors_allowed_origins=_cors_origins, async_mode="gevent")

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATA_PATH = os.path.join(BASE_DIR, "results", "live_dashboard.json")
CONTROL_PATH = os.path.join(BASE_DIR, "results", "control.json")
_last_control = 0.0
_watcher_started = False
_health_cache = {"mtime": None, "data": {}}


@app.after_request
def security_headers(response):
    response.headers.setdefault("X-Content-Type-Options", "nosniff")
    response.headers.setdefault("X-Frame-Options", "SAMEORIGIN")
    response.headers.setdefault("Referrer-Policy", "strict-origin-when-cross-origin")
    response.headers.setdefault(
        "Permissions-Policy", "camera=(), microphone=(), geolocation=()"
    )
    return response


def _simulation_status():
    try:
        mtime = os.path.getmtime(DATA_PATH)
        age = max(0.0, time.time() - mtime)
        if _health_cache["mtime"] != mtime:
            with open(DATA_PATH, encoding="utf-8") as f:
                _health_cache["data"] = json.load(f)
            _health_cache["mtime"] = mtime
        data = _health_cache["data"]
        return {
            "simulation_status": "live" if age <= 5 else "stale",
            "simulation_age_seconds": round(age, 3),
            "simulation_step": data.get("step"),
            "simulation_topology": (data.get("config") or {}).get("topology"),
        }
    except (FileNotFoundError, json.JSONDecodeError, OSError):
        return {
            "simulation_status": "missing",
            "simulation_age_seconds": None,
            "simulation_step": None,
            "simulation_topology": None,
        }


def watch_json():
    """Emit each atomically published trainer snapshot to dashboard clients."""
    last_mtime = 0
    os.makedirs(os.path.dirname(DATA_PATH), exist_ok=True)
    while True:
        try:
            if os.path.exists(DATA_PATH):
                mtime = os.path.getmtime(DATA_PATH)
                if mtime > last_mtime:
                    with open(DATA_PATH, encoding="utf-8") as f:
                        data = json.load(f)
                    if data:
                        socketio.emit("update", data)
                    last_mtime = mtime
        except (json.JSONDecodeError, PermissionError, FileNotFoundError):
            pass
        except Exception as exc:  # watcher must not kill the dashboard
            print(f"JSON update error: {exc}", flush=True)
        socketio.sleep(0.05)


def start_watcher():
    global _watcher_started
    if not _watcher_started:
        socketio.start_background_task(watch_json)
        _watcher_started = True


@app.route("/health")
def health():
    return jsonify(status="ok", service="emergencelab", version="8", **_simulation_status())


def _bounded_number(data, name, default, low, high):
    value = data.get(name, default)
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ValueError(name)
    value = float(value)
    if not math.isfinite(value) or not low <= value <= high:
        raise ValueError(name)
    return value


@app.route("/api/control", methods=["POST"])
def control():
    """Bounded public demo controls. No credentials, no arbitrary config."""
    global _last_control
    data = request.get_json(silent=True)
    if not isinstance(data, dict):
        return jsonify(error="JSON object required"), 400
    topology = data.get("topology", "ring")
    if topology not in TOPOLOGIES:
        return jsonify(error="invalid topology"), 400
    try:
        noise = _bounded_number(data, "noise_level", 0.35, 0.0, 0.8)
        coupling = _bounded_number(data, "coupling_alpha", 0.35, 0.0, 0.9)
        heterogeneity = _bounded_number(data, "heterogeneity_strength", 0.0, 0.0, 1.0)
        adversary_fraction = _bounded_number(data, "adversary_fraction", 0.0, 0.0, 0.5)
        adversary_strength = _bounded_number(data, "adversary_strength", 0.8, 0.0, 1.0)
        dynamic_probability = _bounded_number(data, "dynamic_rewire_probability", 0.1, 0.0, 1.0)
    except ValueError:
        return jsonify(error="invalid number or value out of range"), 400
    agent_mode = data.get("agent_mode", "homogeneous")
    if agent_mode not in AGENT_MODES:
        return jsonify(error="invalid agent_mode"), 400
    adversary_strategy = data.get("adversary_strategy", "fixed_false")
    if adversary_strategy not in ADVERSARY_STRATEGIES:
        return jsonify(error="invalid adversary_strategy"), 400
    dynamic_topology = data.get("dynamic_topology", False)
    if not isinstance(dynamic_topology, bool):
        return jsonify(error="dynamic_topology must be a boolean"), 400
    dynamic_interval = data.get("dynamic_rewire_interval", 25)
    if isinstance(dynamic_interval, bool) or not isinstance(dynamic_interval, int) or not 1 <= dynamic_interval <= 1000:
        return jsonify(error="dynamic_rewire_interval must be an integer in [1,1000]"), 400
    seed = data.get("seed")
    if seed is not None and (
        isinstance(seed, bool) or not isinstance(seed, int) or not 0 <= seed <= 999_999
    ):
        return jsonify(error="seed must be an integer in [0, 999999]"), 400
    reset = data.get("reset", True)
    if not isinstance(reset, bool):
        return jsonify(error="reset must be a boolean"), 400
    inference_mode = data.get("inference_mode", "log_linear")
    if inference_mode not in INFERENCE_MODES:
        return jsonify(error="invalid inference_mode"), 400
    if inference_mode == "exact_bayes" and topology != "isolated":
        return jsonify(error="exact_bayes requires isolated topology"), 400
    if inference_mode == "exact_bayes" and (agent_mode != "homogeneous" or adversary_fraction != 0.0 or dynamic_topology):
        return jsonify(error="exact_bayes requires homogeneous agents, no adversaries, static topology"), 400

    now = time.time()
    if now - _last_control < 2:
        return jsonify(error="wait 2 seconds between changes"), 429
    payload = {
        "topology": topology,
        "noise_level": noise,
        "coupling_alpha": coupling,
        "communication": topology != "isolated",
        "reset": reset,
        "inference_mode": inference_mode,
        "agent_mode": agent_mode,
        "heterogeneity_strength": heterogeneity,
        "adversary_fraction": adversary_fraction,
        "adversary_strength": adversary_strength,
        "adversary_strategy": adversary_strategy,
        "dynamic_topology": dynamic_topology,
        "dynamic_rewire_interval": dynamic_interval,
        "dynamic_rewire_probability": dynamic_probability,
        "seed": seed,
        "requested_at": now,
    }
    os.makedirs(os.path.dirname(CONTROL_PATH), exist_ok=True)
    tmp = CONTROL_PATH + ".tmp"
    with open(tmp, "w", encoding="utf-8") as f:
        json.dump(payload, f)
    os.replace(tmp, CONTROL_PATH)
    _last_control = now
    return jsonify(status="accepted", control=payload)


@app.route("/api/snapshot")
def snapshot():
    """Latest atomically published simulation snapshot (dashboard polling)."""
    try:
        with open(DATA_PATH, encoding="utf-8") as f:
            data = json.load(f)
    except (FileNotFoundError, json.JSONDecodeError, OSError):
        return jsonify(error="snapshot unavailable"), 503
    response = jsonify(data)
    response.headers["Cache-Control"] = "no-store"
    return response


@app.route("/")
def index():
    return render_template("index.html")
