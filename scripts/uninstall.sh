#!/usr/bin/env bash
# Remove the installed tools. User histories, queues and logins stay in place.
set -euo pipefail
cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.."
exec /usr/bin/python3 -IB scripts/install.py uninstall "$@"
