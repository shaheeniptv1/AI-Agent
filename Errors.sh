#!/usr/bin/env sh
# POSIX/CI entry point for the shared seven-check verification gate.
set -u

SCRIPT_DIR=$(CDPATH= cd -- "$(dirname -- "$0")" && pwd)
exec "${PYTHON:-python3}" "$SCRIPT_DIR/Errors.py"
