#!/usr/bin/env bash
# Run OpenClaw with this project's own config and state, for example: openclaw/run.sh gateway run
# "openclaw/run.sh chat" starts the Gateway if needed, opens the chat, and stops that Gateway when you leave.
# "openclaw/run.sh watch" shows, in a second terminal, what the agents and the paper's code are doing.
export REPRO_HOME=${REPRO_HOME:-$HOME/.paper-reproducer}
export OPENCLAW_STATE_DIR=$REPRO_HOME/openclaw OPENCLAW_CONFIG_PATH=$REPRO_HOME/openclaw/openclaw.json
[ "${1:-}" = watch ] && PYTHONPATH=$(dirname "${BASH_SOURCE[0]}")/../harness exec python3 -m repro watch
tools=$HOME/.paper-reproducer/tools
[ -d "$tools" ] && export PATH=$tools/openclaw/bin:$tools/node/bin:$PATH
[ -f "$OPENCLAW_CONFIG_PATH" ] || { echo "run this first: PYTHONPATH=harness python3 -m repro setup" >&2; exit 1; }
# Only the token is read from .env. The file is not run as a script.
env=$(dirname "${BASH_SOURCE[0]}")/../.env
[ -f "$env" ] && token=$(sed -n 's/^TELEGRAM_BOT_TOKEN=//p' "$env" | tail -n 1 | tr -d "\"' \r")
[ -n "${token:-}" ] && export TELEGRAM_BOT_TOKEN=$token
# Without this, OpenClaw revives the conversation that a restart cut off, and it then competes with the new one for the same case.
export OPENCLAW_GATEWAY_RESTART_RESUME_SCOPE=${OPENCLAW_GATEWAY_RESTART_RESUME_SCOPE:-$(date +%s)}
if [ "${1:-}" = chat ]; then
  up() { curl -s -o /dev/null --max-time 2 http://127.0.0.1:18790/; }
  if ! up; then
    log=$REPRO_HOME/openclaw/gateway.log
    openclaw gateway run </dev/null >"$log" 2>&1 & gateway=$!
    trap 'kill "$gateway" 2>/dev/null; wait "$gateway" 2>/dev/null' EXIT
    echo "Starting OpenClaw..."
    for _ in $(seq 90); do up && break; kill -0 "$gateway" 2>/dev/null || break; sleep 1; done
    up || { tail -n 15 "$log" >&2; echo "OpenClaw did not start. The full log is $log" >&2; exit 1; }
  fi
  # A new conversation each time. The case itself is on disk, and an old conversation only fills a small model's memory.
  openclaw tui --session "agent:lead:chat-$(date +%m%d-%H%M%S)"
  exit
fi
exec openclaw "$@"
