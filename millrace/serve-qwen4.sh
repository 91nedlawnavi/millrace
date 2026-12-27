#!/usr/bin/env bash
set -euo pipefail

if (( $# != 1 )); then
    echo "Usage: $0 /path/to/llama-server" >&2
    exit 2
fi

server=$(realpath "$1")
models=$(realpath "${MILLRACE_MODELS:-$HOME/models/qwen4-35b-a3b-uncensored}")
target=$models/Qwen4-35B-A3B-Q4_K_M.gguf
draft=$models/Qwen4-35B-A3B-DFlash2-Q4_K_M.gguf
port=18925
load_mode=${MILLRACE_LOAD_MODE:-none}
export XDG_RUNTIME_DIR=${XDG_RUNTIME_DIR:-/run/user/$(id -u)}
export DBUS_SESSION_BUS_ADDRESS=${DBUS_SESSION_BUS_ADDRESS:-unix:path=$XDG_RUNTIME_DIR/bus}

if [[ ! -x $server || ! -r $target || ! -r $draft ]]; then
    echo 'The server binary and both Qwen4 GGUFs must be readable.' >&2
    exit 2
fi
if pgrep -x llama-server >/dev/null; then
    echo 'A llama-server process is already running on this host.' >&2
    exit 1
fi

exec systemd-run --user --unit=millrace-qwen4.service --wait --pipe --collect \
    --setenv="MILLRACE_PROFILE=${MILLRACE_PROFILE:-0}" \
    -p MemoryMax=21G -p MemorySwapMax=0 -p OOMScoreAdjust=700 -p LimitCORE=0 \
    "$server" -m "$target" -md "$draft" --alias qwen4-35b-a3b \
    --host 127.0.0.1 --port "$port" --no-ui --no-slots \
    --cors-origins "http://127.0.0.1:$port,http://localhost:$port" --no-cors-credentials \
    -np 1 -c 65536 -b 1024 -ub 192 -t 4 -tb 4 -Cr 0-3 -Crb 0-3 \
    --cpu-strict 1 --cpu-strict-batch 1 --poll 100 --poll-batch 100 \
    -ngl all --cpu-moe -ngld all -fit off -ot per_layer_token_embd=CPU \
    --load-mode "$load_mode" --lazy-mode on --no-repack --no-host --no-op-offload \
    --moe-cache-mib 896 --moe-cache-cpu-share 0.985 -fa on -ctk q4_0 -ctv q4_0 \
    --cache-ram 0 --ctx-checkpoints 2 --spec-type ngram-mod,draft-dflash2 \
    --spec-ngram-mod-n-match 10 --spec-ngram-mod-n-min 2 --spec-ngram-mod-n-max 7 \
    --spec-draft-n-max 2 --spec-draft-p-min 0.30 --spec-draft-n-ubatch 32 -lv 4
