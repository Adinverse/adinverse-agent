#!/usr/bin/env bash
# Start / stop / check the local model server. Defaults live in local_executor/server.py.
cd "$(dirname "$(readlink -f "$0")")" && exec python3 -m local_executor.server "$@"
