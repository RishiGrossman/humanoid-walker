#!/bin/bash
set -euo pipefail
cd "$(dirname "$0")"
command_name="${1:-help}"
if [ "$#" -gt 0 ]; then shift; fi
if [ "$command_name" = setup ]; then
    python3 -m venv .venv
    .venv/bin/python -m pip install -r requirements.txt
    exit 0
fi
if [ -x .venv/bin/python ]; then
    python_bin="$PWD/.venv/bin/python"
elif [ -x ../../work/venv/bin/python ]; then
    python_bin="$(cd ../../work/venv/bin && pwd)/python"
else
    echo 'Run bash run.sh setup first (Python 3.11+ recommended).'
    exit 1
fi
case "$command_name" in
    viewer)
        if [ "$(uname -s)" = Darwin ]; then
            exec "$python_bin" "$(dirname "$python_bin")/mjpython" view_mujoco.py "$@"
        else
            exec "$python_bin" view_mujoco.py "$@"
        fi ;;

    background) exec "$python_bin" background.py "$@" ;;
    train) exec "$python_bin" train.py "$@" ;;
    watch) exec "$python_bin" play.py "$@" ;;
    evaluate) exec "$python_bin" play.py --headless "$@" ;;
    record) exec "$python_bin" play.py --video humanoid.mp4 "$@" ;;
    dashboard) exec "$python_bin" dashboard.py "$@" ;;
    tensorboard) exec "$python_bin" -m tensorboard.main --logdir runs --host localhost "$@" ;;
    *) echo 'Usage: bash run.sh {setup|train|watch|evaluate|record|viewer|dashboard|background|tensorboard} [options]' ;;
esac
