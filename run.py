"""EmergenceLab v8 production entry point.

A daemon process advances the simulation and atomically publishes snapshots;
the main process serves the Flask-SocketIO dashboard.
"""
import logging
import multiprocessing
import os
import signal

from simulation.trainer import Trainer
from visualization.websocket import app, socketio, start_watcher

logging.basicConfig(level=logging.INFO, format="%(asctime)s | %(levelname)s | %(message)s")
logger = logging.getLogger("EmergenceLab")


def _run_simulation():
    Trainer().train()


def main():
    logger.info("Initializing EmergenceLab v8")
    sim_process = multiprocessing.Process(target=_run_simulation, daemon=True)
    sim_process.start()

    def _shutdown(signum, frame):
        raise KeyboardInterrupt

    # Docker/Render send SIGTERM; route it through the cleanup path so the
    # simulation child is terminated instead of orphaned.
    signal.signal(signal.SIGTERM, _shutdown)
    signal.signal(signal.SIGINT, _shutdown)
    logger.info("Simulation process started (PID: %s)", sim_process.pid)
    start_watcher()
    try:
        socketio.run(
            app,
            host="0.0.0.0",
            port=int(os.environ.get("PORT", "5000")),
            use_reloader=False,
            log_output=False,
            allow_unsafe_werkzeug=True,
        )
    except KeyboardInterrupt:
        logger.warning("Manual interruption; shutting down")
    finally:
        if sim_process.is_alive():
            sim_process.terminate()
            sim_process.join(timeout=5)
        logger.info("EmergenceLab v8 terminated")


if __name__ == "__main__":
    main()
