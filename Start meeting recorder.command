#!/bin/zsh
# Double-click for any online call (Zoom, Meet, Discord...). The call app must play through a device that includes "BlackHole 2ch".
cd "$(dirname "$0")"
exec .venv/bin/python meetrec.py start --profile default
