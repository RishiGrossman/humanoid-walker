"""Start the local dashboard detached from Terminal, then control it over HTTP."""
import argparse
import json
from pathlib import Path
import subprocess
import sys
import time
import urllib.request
import urllib.error

ROOT = Path(__file__).resolve().parent
URL = 'http://127.0.0.1:8768'


def request(path, body=None):
    req = urllib.request.Request(URL + path,
        data=None if body is None else json.dumps(body).encode(),
        headers={'Content-Type': 'application/json'})
    with urllib.request.urlopen(req, timeout=5) as response:
        return json.load(response)


def ensure_server():
    try:
        request('/api/state')
        return
    except urllib.error.URLError:
        pass
    (ROOT / 'runs').mkdir(exist_ok=True)
    with (ROOT / 'runs/dashboard.log').open('a') as log:
        process = subprocess.Popen([sys.executable, '-u', str(ROOT / 'dashboard.py')],
            cwd=ROOT, stdin=subprocess.DEVNULL, stdout=log, stderr=subprocess.STDOUT,
            start_new_session=True, close_fds=True)
    for _ in range(40):
        try:
            request('/api/state')
            return
        except urllib.error.URLError:
            if process.poll() is not None:
                raise RuntimeError('Dashboard failed to start; see runs/dashboard.log')
            time.sleep(.25)
    raise RuntimeError('Dashboard did not become ready; see runs/dashboard.log')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('command', choices=['start', 'train', 'status', 'stop'], nargs='?', default='start')
    budget_group = parser.add_mutually_exclusive_group()
    budget_group.add_argument('--attempts', type=int, default=10000)
    budget_group.add_argument('--hours', type=float)
    args = parser.parse_args()
    if args.attempts <= 0:
        parser.error('--attempts must be positive')
    if args.command in ('start', 'train'):
        ensure_server()
    if args.command == 'train':
        print(json.dumps(request('/api/start', {'mode': 'hours' if args.hours is not None else 'attempts', 'budget': args.hours if args.hours is not None else args.attempts, 'resume': 'auto'}), indent=2))
    elif args.command == 'stop':
        print(request('/api/stop', {})['message'])
    elif args.command == 'status':
        state = request('/api/state')
        active = next((run for run in state['runs'] if run['name'] == state['active']), None)
        print(json.dumps(active['status'] if active else {'state': 'idle'}, indent=2))
    print(f'Dashboard: {URL} — view progress and stop training here.')
    if args.command in ('start', 'train'):
        print('You can close Terminal. Sleep or shutdown still pauses/stops local computation.')


if __name__ == '__main__':
    try:
        main()
    except (urllib.error.URLError, RuntimeError) as error:
        raise SystemExit(str(error))
