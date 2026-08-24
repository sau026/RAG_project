#!/usr/bin/env bash
trap 'kill 0' EXIT
./.venv/bin/uvicorn api.main:app --reload &
./.venv/bin/python -m http.server 3000 --directory frontend &
wait
