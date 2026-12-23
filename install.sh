#!/usr/bin/env bash
# Sets everything up, or says what is missing. Safe to run again. It needs no root rights: Node and OpenClaw go to
# ~/.paper-reproducer/tools, and an OpenClaw that you already use stays as it is.
set -euo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")"
version=2026.12.17  # Of OpenClaw. This is the one that the project was tested with.
tools=$HOME/.paper-reproducer/tools
stop() { echo; echo "$*" >&2; exit 1; }
get() { curl -fsSL --retry 3 "$@"; }

[ "$(uname -s)" = Linux ] || stop "This needs Linux. On Windows, run it inside WSL2. guide/setup.md says how."
command -v curl >/dev/null || stop "This needs curl. Install it, for example with: sudo apt install curl"
python3 -c 'import sys; sys.exit(sys.version_info < (3, 11))' 2>/dev/null || stop "This needs Python 3.11 or newer, as python3."
export PYTHONPATH=$PWD/harness

echo "1. Your computer"
python3 -m repro check || stop "Something is missing. Fix that first, then run this again."

echo "2. OpenClaw $version"
export PATH=$tools/openclaw/bin:$tools/node/bin:$PATH
ready() { [ -x "$tools/openclaw/bin/openclaw" ] && [[ $(OPENCLAW_STATE_DIR=$tools/../openclaw openclaw --version 2>/dev/null) == *"$version"* ]]; }
if ! ready; then
  if ! "$tools/node/bin/node" --version >/dev/null 2>&1; then
    case $(uname -m) in x86_64) cpu=x64 ;; aarch64) cpu=arm64 ;; *) stop "There is no Node for this processor: $(uname -m)" ;; esac
    site=https://nodejs.org/dist/latest-v26.x
    sum=$(get "$site/SHASUMS256.txt" | grep "linux-$cpu.tar.gz$") || stop "Node could not be downloaded from $site. Is the internet connection working?"
    file=${sum##* }
    echo "   downloading $file"
    tmp=$(mktemp -d)
    trap 'rm -rf "$tmp"' EXIT
    get -o "$tmp/$file" "$site/$file"
    (cd "$tmp" && sha256sum --quiet -c <<<"$sum") || stop "The download of Node is damaged. Run this again."
    mkdir -p "$tools/node"
    tar -xzf "$tmp/$file" -C "$tools/node" --strip-components=1
  fi
  echo "   downloading OpenClaw, which takes a few minutes"
  npm install --global --prefix "$tools/openclaw" "openclaw@$version" --allow-scripts=openclaw --no-fund --no-audit --no-update-notifier --loglevel=error
  ready || stop "OpenClaw was installed, but does not start. Please report this: https://github.com/06pratyush/openclaw-paper-reproducer/issues"
fi
echo "   ok"

echo "3. The local model"
made=$(python3 -m repro setup) || exit 1
echo "   $(sed -n 's/^ *"model": "\(.*\)",$/\1/p' <<<"$made"), with all of it on the GPU"

cat <<'TEXT'

Ready. Open the chat:

  bash openclaw/run.sh chat

and type, for example:

  Reproduce sgc in auto mode.
TEXT
