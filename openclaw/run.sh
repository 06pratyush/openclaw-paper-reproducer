#!/usr/bin/env bash
# Run OpenClaw with this project's own config and state, for example: openclaw/run.sh gateway run
export REPRO_HOME=${REPRO_HOME:-$HOME/.paper-reproducer}
export OPENCLAW_STATE_DIR=$REPRO_HOME/openclaw OPENCLAW_CONFIG_PATH=$REPRO_HOME/openclaw/openclaw.json
tools=$HOME/.paper-reproducer/tools
[ -d "$tools" ] && export PATH=$tools/openclaw/bin:$tools/node/bin:$PATH
[ -f "$OPENCLAW_CONFIG_PATH" ] || { echo "run this first: PYTHONPATH=harness python3 -m repro setup" >&2; exit 1; }
# Only the token is read from .env. The file is not run as a script.
env=$(dirname "${BASH_SOURCE[0]}")/../.env
[ -f "$env" ] && token=$(sed -n 's/^TELEGRAM_BOT_TOKEN=//p' "$env" | tail -n 1 | tr -d "\"' \r")
[ -n "${token:-}" ] && export TELEGRAM_BOT_TOKEN=$token
exec openclaw "$@"
