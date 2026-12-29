# =============================================================================
# 🛡️ EmergenceLab v6 — Real-Time WebSocket Dashboard
# File         : websocket.py
# Author       : AHMED ZARAI
# Purpose      : Serve live cognitive dashboard updates via Flask-SocketIO
# =============================================================================

import os
import json
import time
from flask import Flask, jsonify, render_template, request
from flask_socketio import SocketIO

app = Flask(__name__, template_folder="templates", static_folder="static")

socketio = SocketIO(
    app,
    cors_allowed_origins="*",
    async_mode='gevent'
)

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATA_PATH = os.path.join(BASE_DIR, "results", "live_dashboard.json")
CONTROL_PATH = os.path.join(BASE_DIR, "results", "control.json")
_last_control = 0

def watch_json():
    """
    RESILIENT WATCHER: Synchronized with the Atomic Trainer.
    Handles the micro-second 'file rotation' without crashing.
    """
    last_mtime = 0
    os.makedirs(os.path.dirname(DATA_PATH), exist_ok=True)
    
    while True:
        try:
            if os.path.exists(DATA_PATH):
                mtime = os.path.getmtime(DATA_PATH)
                if mtime > last_mtime:
                    with open(DATA_PATH, "r") as f:
                        # json.load is direct and memory-safe
                        data = json.load(f)
                        if data:
                            socketio.emit("update", data)
                    last_mtime = mtime

        except (json.JSONDecodeError, PermissionError, FileNotFoundError):
            # These occur momentarily during os.replace(); we ignore them.
            pass
        except Exception as e:
            print(f"⚠️ JSON update error: {e}")
        
        socketio.sleep(0.05) # 20Hz refresh for smooth physics

# =============================================================================
# 🌐 Flask Routes
# =============================================================================
@app.route("/health")
def health():
    return jsonify(status="ok", service="emergencelab", version="6")

@app.route("/api/control", methods=["POST"])
def control():
    """Bounded public demo controls. No credentials, no arbitrary code/config."""
    global _last_control
    now = time.time()
    if now - _last_control < 2:
        return jsonify(error="wait 2 seconds between changes"), 429
    data = request.get_json(silent=True) or {}
    topology = data.get("topology", "ring")
    if topology not in {"isolated", "ring", "star", "complete"}:
        return jsonify(error="invalid topology"), 400
    try:
        noise = float(data.get("noise_level", 0.35))
        coupling = float(data.get("coupling_alpha", 0.35))
    except (TypeError, ValueError):
        return jsonify(error="invalid number"), 400
    if not (0 <= noise <= 0.8 and 0 <= coupling <= 0.9):
        return jsonify(error="value out of range"), 400
    payload = {"topology": topology, "noise_level": noise, "coupling_alpha": coupling,
               "communication": topology != "isolated", "reset": bool(data.get("reset", True)),
               "requested_at": now}
    os.makedirs(os.path.dirname(CONTROL_PATH), exist_ok=True)
    tmp = CONTROL_PATH + ".tmp"
    with open(tmp, "w", encoding="utf-8") as f:
        json.dump(payload, f)
    os.replace(tmp, CONTROL_PATH)
    _last_control = now
    return jsonify(status="accepted", control=payload)

@app.route("/")
def index():
    """Render the main dashboard interface."""
    return render_template("index.html")



# =============================================================================
# 🧵 Start Watcher Thread Automatically
# =============================================================================
socketio.start_background_task(watch_json)