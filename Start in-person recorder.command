#!/bin/zsh
# Double-click for a meeting in the room. Uses the Mac mic only and tells every voice apart.
cd "$(dirname "$0")"
exec .venv/bin/python meetrec.py start --profile default --room --title "In-person meeting"
