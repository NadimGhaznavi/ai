#!/bin/sh
set -eu
python3 -m venv .venv
.venv/bin/python -m pip install --require-hashes --only-binary=:all: -r requirements.txt
.venv/bin/python -B -m unittest discover -s tests
.venv/bin/python -B -m unittest nextrel.test_nextrel
