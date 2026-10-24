#!/usr/bin/env bash
# Launch the RhodopSIN desktop application (pass CLI arguments to use the command-line interface)
cd "$(dirname "$0")"
if [ -x .venv/bin/python ]; then
    exec .venv/bin/python -m rhodopsin "$@"
else
    exec python3 -m rhodopsin "$@"
fi
