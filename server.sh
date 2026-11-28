#!/usr/bin/env bash
# Start / stop / check the local model server. Defaults live in adinverse_agent/server.py.
cd "$(dirname "$(readlink -f "$0")")" && exec python3 -m adinverse_agent.server "$@"
