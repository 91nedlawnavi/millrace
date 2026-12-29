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
load_mode=${MILLRACE_LOAD_MODE:-}
if [[ -z $load_mode ]]; then
    available_kib=$(awk '$1 == "MemAvailable:" { print $2; exit }' /proc/meminfo)
    if (( available_kib >= 20 * 1024 * 1024 )); then
        load_mode=none
    else
        load_mode=mmap
    fi
fi
default_cache_mib=896
if [[ $load_mode == mmap ]]; then
    default_cache_mib=768
fi
cache_mib=${MILLRACE_CACHE_MIB:-$default_cache_mib}
adaptive_cache=${MILLRACE_ADAPTIVE_CACHE:-0}
default_cpu_share=0.985
if [[ $adaptive_cache == 1 ]]; then
    default_cpu_share=0.995
fi
cpu_share=${MILLRACE_CACHE_CPU_SHARE:-$default_cpu_share}
slot_args=(--no-slots)
if [[ -n ${MILLRACE_SLOT_DIR:-} ]]; then
    slot_args=(--slots --slot-save-path "$(realpath -e "$MILLRACE_SLOT_DIR")")
fi
prefill_threads=${MILLRACE_PREFILL_THREADS:-4}
case "$prefill_threads" in
    1|2|3|4|5|6|7|8) ;;
    *) echo 'MILLRACE_PREFILL_THREADS must be between 1 and 8.' >&2; exit 2 ;;
esac
openmp_env=()
if [[ -n ${GOMP_SPINCOUNT:-} ]]; then
    openmp_env=(--setenv="GOMP_SPINCOUNT=$GOMP_SPINCOUNT")
fi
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

printf 'Millrace Qwen4 loading mode %s, expert cache %s MiB\n' "$load_mode" "$cache_mib" >&2
exec systemd-run --user --unit=millrace-qwen4.service --wait --pipe --collect \
    --setenv="MILLRACE_V2=${MILLRACE_V2:-0}" \
    --setenv="MILLRACE_SKIP_ZERO=${MILLRACE_SKIP_ZERO:-0}" \
    --setenv="MILLRACE_BATCH_EXPERTS=${MILLRACE_BATCH_EXPERTS:-0}" \
    --setenv="MILLRACE_PAIR_Q4=${MILLRACE_PAIR_Q4:-0}" \
    --setenv="MILLRACE_DIRECT_ROUTES=${MILLRACE_DIRECT_ROUTES:-0}" \
    --setenv="MILLRACE_FULL_BLOCK=${MILLRACE_FULL_BLOCK:-0}" \
    --setenv="MILLRACE_ADAPTIVE_DRAFT=${MILLRACE_ADAPTIVE_DRAFT:-0}" \
    --setenv="MILLRACE_SPLIT_THREADS=${MILLRACE_SPLIT_THREADS:-0}" \
    --setenv="MILLRACE_PROFILE=${MILLRACE_PROFILE:-0}" \
    --setenv="MILLRACE_ADAPTIVE_CACHE=$adaptive_cache" \
    --setenv="MILLRACE_PREFETCH_EXPERTS=${MILLRACE_PREFETCH_EXPERTS:-0}" \
    --setenv="MILLRACE_STAGE_EXPERTS=${MILLRACE_STAGE_EXPERTS:-0}" \
    "${openmp_env[@]}" \
    -p MemoryMax=21G -p MemorySwapMax=0 -p OOMScoreAdjust=700 -p LimitCORE=0 \
    "$server" -m "$target" -md "$draft" --alias qwen4-35b-a3b \
    --host 127.0.0.1 --port "$port" --no-ui "${slot_args[@]}" \
    --cors-origins "http://127.0.0.1:$port,http://localhost:$port" --no-cors-credentials \
    -np 1 -c 65536 -b 1024 -ub 192 -t 4 -tb "$prefill_threads" -Cr 0-3 -Crb "0-$((prefill_threads - 1))" \
    --cpu-strict 1 --cpu-strict-batch 1 --poll 100 --poll-batch 100 \
    -ngl all --cpu-moe -ngld all -fit off -ot per_layer_token_embd=CPU \
    --load-mode "$load_mode" --lazy-mode on --no-repack --no-host --no-op-offload \
    --moe-cache-mib "$cache_mib" --moe-cache-cpu-share "$cpu_share" -fa on -ctk q4_0 -ctv q4_0 \
    --cache-ram 0 --ctx-checkpoints 2 --spec-type ngram-mod,draft-dflash2 \
    --spec-ngram-mod-n-match 10 --spec-ngram-mod-n-min 2 --spec-ngram-mod-n-max 7 \
    --spec-draft-n-max 2 --spec-draft-p-min 0.30 --spec-draft-n-ubatch 32 -lv 4
