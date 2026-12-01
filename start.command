#!/bin/sh
set -eu
cd -- "$(dirname -- "$0")"
if [ ! -x .venv/bin/python ]; then
  printf '%s\n' 'Create the Python environment using the setup instructions in README.md first.' >&2
  exit 1
fi
printf '%s\n' 'CareerFit AI will open at http://127.0.0.1:8000. Press Control-C to stop.'
exec .venv/bin/python -m careerfit.cli serve "$@"
