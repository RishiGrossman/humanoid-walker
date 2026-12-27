"""Local training controls, live charts, and software-rendered video previews."""
import argparse
import csv
from datetime import datetime
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
import os
import math
from pathlib import Path
import re
import subprocess
import sys
import threading
from urllib.parse import urlparse
from checkpoints import best_checkpoint

ROOT = Path(__file__).resolve().parent
RUNS = ROOT / "runs"
LOCK = threading.Lock()
trainer = None
active_run = None
preview = None
preview_run = None


def run_path(name):
    if not isinstance(name, str) or not re.fullmatch(r"[A-Za-z0-9_-]+", name):
        raise ValueError("Invalid run name")
    path = RUNS / name
    if path.is_symlink():
        raise ValueError("Run folders cannot be symbolic links")
    return path


def read_json(path, default=None):
    try:
        return json.loads(path.read_text())
    except (OSError, ValueError):
        return {} if default is None else default


def read_csv(path):
    try:
        with path.open() as f:
            return list(csv.DictReader(line for line in f if not line.startswith("#")))
    except OSError:
        return []


def state():
    runs = []
    for folder in sorted(RUNS.iterdir() if RUNS.exists() else [], key=lambda p: p.stat().st_mtime, reverse=True):
        if not folder.is_dir() or folder.is_symlink():
            continue
        episodes = []
        for monitor in (folder / "episodes").glob("*.monitor.csv"):
            for row in read_csv(monitor):
                try:
                    episodes.append((float(row["t"]), float(row["r"]), int(row["l"])))
                except (ValueError, TypeError, KeyError):
                    pass  # The trainer may currently be writing the last row.
        episodes.sort()
        points = []
        stride = max(1, len(episodes) // 400)
        for i in sorted(set(range(0, len(episodes), stride)) | ({len(episodes) - 1} if episodes else set())):
            window = episodes[max(0, i - 49):i + 1]
            points.append({"attempt": i + 1, "reward": sum(e[1] for e in window) / len(window),
                           "seconds": sum(e[2] for e in window) / len(window) * 0.015})
        status = read_json(folder / "status.json")
        running = trainer is not None and trainer.poll() is None and active_run == folder.name
        if not running and status.get("state") == "training":
            status["state"] = "inactive"
        runs.append(dict(name=folder.name, status=status, running=running,
                         episodes=len(episodes), points=points,
                         evaluations=read_csv(folder / "evaluations.csv"),
                         checkpoints=[kind for kind in ("best", "latest")
                                      if (folder / kind / "model.zip").exists()],
                         video=(folder / "preview.mp4").exists()))
    chosen = best_checkpoint(RUNS)
    return dict(runs=runs, automatic_resume=(dict(run=chosen["path"].parent.name, reward=chosen["reward"]) if chosen else None),
                active=active_run if trainer and trainer.poll() is None else None,
                preview_running=preview_run if preview and preview.poll() is None else None,
                preview_error=(preview.returncode != 0 if preview and preview.poll() is not None else False))


class Handler(BaseHTTPRequestHandler):
    def log_message(self, *_):
        pass

    def send(self, code, content, content_type="application/json"):
        data = json.dumps(content).encode() if content_type == "application/json" else content
        self.send_response(code)
        self.send_header("Content-Type", content_type)
        self.send_header("Content-Length", str(len(data)))
        self.send_header("Cache-Control", "no-store")
        self.end_headers()
        self.wfile.write(data)

    def do_GET(self):
        path = urlparse(self.path).path
        if path == "/":
            return self.send(200, (ROOT / "dashboard.html").read_bytes(), "text/html; charset=utf-8")
        if path == "/api/state":
            with LOCK:
                return self.send(200, state())
        if path.startswith("/video/"):
            try:
                video = run_path(path.removeprefix("/video/")) / "preview.mp4"
                return self.send(200, video.read_bytes(), "video/mp4")
            except (ValueError, OSError):
                return self.send(404, {"error": "Preview not found"})
        self.send(404, {"error": "Not found"})

    def do_POST(self):
        global trainer, active_run, preview, preview_run
        # Only same-origin JSON requests can control local processes.
        origin = self.headers.get("Origin")
        if origin and origin != f"http://{self.headers.get('Host')}":
            return self.send(403, {"error": "Origin rejected"})
        if self.headers.get("Content-Type") != "application/json":
            return self.send(415, {"error": "JSON required"})
        try:
            length = int(self.headers.get("Content-Length", 0))
            if not 0 < length <= 4096:
                raise ValueError("Invalid request size")
            body = json.loads(self.rfile.read(length))
            with LOCK:
                if self.path == "/api/restart":
                    if (trainer and trainer.poll() is None) or (preview and preview.poll() is None):
                        raise ValueError("Stop active training and wait for previews before restarting")
                    self.send(200, {"message": "Restarting dashboard"})
                    self.server.restart_requested = True
                    threading.Thread(target=self.server.shutdown, daemon=True).start()
                    return
                if self.path == "/api/start":
                    if trainer and trainer.poll() is None:
                        raise ValueError("Stop the active training run before starting another")
                    budget = body.get("budget")
                    if type(budget) not in (int, float) or not math.isfinite(budget) or not 0 < budget <= 100_000_000:
                        raise ValueError("Budget must be a whole number between 1 and 100,000,000")
                    mode = body.get("mode", "attempts")
                    if mode not in ("attempts", "steps", "hours"):
                        raise ValueError("Choose attempts, steps, or hours")
                    if mode != "hours" and type(budget) is not int:
                        raise ValueError("Attempts and steps must be whole numbers")
                    if mode == "hours" and budget > 168:
                        raise ValueError("Time limit must be at most 168 hours")
                    name = datetime.now().strftime("session-%Y%m%d-%H%M%S-%f")
                    run = run_path(name)
                    command = [sys.executable, "-u", "train.py", "--parallel", "--envs", "8", "--run", str(run),
                               f"--{mode}", str(budget), "--eval-every", "25000", "--eval-episodes", "3"]
                    resume = body.get("resume", "auto")
                    chosen_path = None
                    if resume == "auto":
                        chosen = best_checkpoint(RUNS)
                        if chosen:
                            chosen_path = chosen["path"]
                    elif resume:
                        prior = run_path(resume)
                        kind = "best" if (prior / "best" / "model.zip").exists() else "latest"
                        if not (prior / kind / "normalize.pkl").exists():
                            raise ValueError("That run has no saved checkpoint yet")
                        chosen_path = prior / kind
                    command += ["--resume", str(chosen_path)] if chosen_path else ["--from-scratch"]
                    # Hold an idle-sleep assertion only while training, not while idle.
                    if sys.platform == 'darwin':
                        command = ['/usr/bin/caffeinate', '-i'] + command
                    RUNS.mkdir(exist_ok=True)
                    with (RUNS / f"{name}.log").open("w") as output:
                        trainer = subprocess.Popen(command, cwd=ROOT, stdout=output, stderr=subprocess.STDOUT)
                    active_run = name
                    return self.send(200, {"run": name, "resumed_from": str(chosen_path) if chosen_path else None})
                if self.path == "/api/stop":
                    if trainer and trainer.poll() is None:
                        if not (run_path(active_run) / "config.json").exists():
                            raise ValueError("The trainer is still starting; try Stop again in a moment")
                        (run_path(active_run) / "STOP").touch()
                    return self.send(200, {"message": "Stop requested; saving checkpoint"})
                if self.path == "/api/preview":
                    if preview and preview.poll() is None:
                        raise ValueError("A preview is already being rendered")
                    run = run_path(body.get("run"))
                    kind = "best" if (run / "best" / "model.zip").exists() else "latest"
                    if not (run / kind / "model.zip").exists():
                        raise ValueError("Wait for the first saved checkpoint")
                    # Avoid reading a best checkpoint while a trainer replaces it.
                    snapshots = sorted(p for p in (run / "checkpoints").glob("step_*")
                                       if (p / "metadata.json").exists())
                    checkpoint = snapshots[-2] if len(snapshots) > 1 and trainer and trainer.poll() is None else run / kind
                    with (run / "preview.log").open("w") as output:
                        preview = subprocess.Popen([sys.executable, "play.py", "--checkpoint", str(checkpoint),
                            "--episodes", "2", "--video", str(run / "preview.mp4")],
                            cwd=ROOT, stdout=output, stderr=subprocess.STDOUT)
                    preview_run = run.name
                    return self.send(200, {"message": "Rendering two episodes"})
                self.send(404, {"error": "Not found"})
        except (ValueError, TypeError, OSError) as error:
            self.send(400, {"error": str(error)})


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--port", type=int, default=8768)
    args = p.parse_args()
    server = ThreadingHTTPServer(("127.0.0.1", args.port), Handler)
    print(f"Humanoid Lab: http://127.0.0.1:{args.port}", flush=True)
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        if trainer and trainer.poll() is None:
            run_path(active_run).mkdir(exist_ok=True)
            (run_path(active_run) / "STOP").touch()
            trainer.wait(timeout=60)
        server.server_close()
    if getattr(server, "restart_requested", False):
        os.execv(sys.executable, [sys.executable, *sys.argv])


if __name__ == "__main__":
    main()
