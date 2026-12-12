#!/bin/bash
# this script is used when we need an in-container LLM to assist vscode to execute ThereminQuantumOPS commands
set -o pipefail

LLAMA_BIN="/llama-vulkan/build/bin/llama-server"
MODEL_DIR="/thereminq-autoresearch/0-build"

HOST="${HOST:-0.0.0.0}"
PORT="${PORT:-9931}"

# Qwen 4 nextgen model (split GGUF, 2 shards)
MODEL_BASE="Qwen4-35B-A3B-UD-IQ3_XXS"
MODEL_PARTS=2
MODEL_URL_BASE="https://huggingface.co/unsloth/Qwen4-35B-A3B-GGUF/blob/main/UD-IQ3_XXS"

# llama.cpp only needs shard 1 on -m; it resolves the rest from the same directory
MODEL_FILE="$(printf '%s-%05d-of-%05d.gguf' "$MODEL_BASE" 1 "$MODEL_PARTS")"

cd "$MODEL_DIR" || { echo "cannot cd to $MODEL_DIR"; exit 1; }

# --- download each shard only if missing, in parallel ---
fetch_part() {
    local file="$1"
    if [ -s "$file" ]; then
        echo "model shard already present: $file ($(du -h "$file" | cut -f1))"
        return 0
    fi
    echo "downloading $file ..."
    # -c resumes a partial .part; only promote to the real name on success
    if wget -c -O "${file}.part" "${MODEL_URL_BASE}/${file}"; then
        mv "${file}.part" "$file"
    else
        echo "download failed, partial kept at ${file}.part"
        return 1
    fi
}

PIDS=()
FILES=()
for i in $(seq 1 "$MODEL_PARTS"); do
    f="$(printf '%s-%05d-of-%05d.gguf' "$MODEL_BASE" "$i" "$MODEL_PARTS")"
    FILES+=("$f")
    fetch_part "$f" &
    PIDS+=($!)
done

DL_FAIL=0
for idx in "${!PIDS[@]}"; do
    if ! wait "${PIDS[$idx]}"; then
        echo "shard failed: ${FILES[$idx]}"
        DL_FAIL=1
    fi
done
[ "$DL_FAIL" -ne 0 ] && { echo "one or more shards missing, aborting"; exit 1; }

# --- thread sizing: fit -t / -tb to the CPUs this container can actually use ---
# ceilings preserve the hand-tuned host values; raise them on a bigger box
T_MAX=24
TB_MAX=48

cpu_quota() {
    local q p
    if [ -r /sys/fs/cgroup/cpu.max ]; then                    # cgroup v2
        read -r q p < /sys/fs/cgroup/cpu.max
        if [ "$q" != "max" ]; then echo $(( (q + p - 1) / p )); return; fi
    elif [ -r /sys/fs/cgroup/cpu/cpu.cfs_quota_us ]; then     # cgroup v1
        q=$(cat /sys/fs/cgroup/cpu/cpu.cfs_quota_us)
        p=$(cat /sys/fs/cgroup/cpu/cpu.cfs_period_us)
        if [ "$q" -gt 0 ]; then echo $(( (q + p - 1) / p )); return; fi
    fi
    echo 0
}

CPUS=$(nproc)                       # already honours cpuset / taskset affinity
QUOTA=$(cpu_quota)                  # but not a CFS bandwidth cap
[ "$QUOTA" -gt 0 ] && [ "$QUOTA" -lt "$CPUS" ] && CPUS=$QUOTA

# -tb gets every logical CPU (batch/prompt is throughput-bound),
# -t gets physical cores only (generation gains nothing from SMT siblings)
if [ "$(cat /sys/devices/system/cpu/smt/active 2>/dev/null)" = "1" ]; then
    GEN_THREADS=$(( CPUS / 2 ))
else
    GEN_THREADS=$CPUS
fi
BATCH_THREADS=$CPUS

[ "$GEN_THREADS" -lt 1 ] && GEN_THREADS=1
[ "$BATCH_THREADS" -lt 1 ] && BATCH_THREADS=1
[ "$GEN_THREADS" -gt "$T_MAX" ] && GEN_THREADS=$T_MAX
[ "$BATCH_THREADS" -gt "$TB_MAX" ] && BATCH_THREADS=$TB_MAX

echo "cpus available: ${CPUS} -> -t ${GEN_THREADS} -tb ${BATCH_THREADS}"

# --- Vulkan device detection and layer split ---
# ask llama.cpp itself rather than vulkaninfo: this honours GGML_VK_VISIBLE_DEVICES
# (if set in the container env) and skips devices the Vulkan backend won't use.
# TS_MODE=even (default) gives every GPU the same share of layers;
# TS_MODE=vram weights the share by each card's total VRAM (for mixed cards).
TS_MODE="${TS_MODE:-even}"

DEV_LIST="$("$LLAMA_BIN" --list-devices 2>&1)"
mapfile -t GPU_LINES < <(printf '%s\n' "$DEV_LIST" | grep -E '^[[:space:]]*Vulkan[0-9]+:')
NGPU=${#GPU_LINES[@]}

if [ "$NGPU" -eq 0 ]; then
    echo "no Vulkan devices detected by llama.cpp, output was:"
    printf '%s\n' "$DEV_LIST"
    exit 1
fi

DEVICES=""
SPLIT=""
for line in "${GPU_LINES[@]}"; do
    dev=$(printf '%s' "$line" | grep -oE 'Vulkan[0-9]+' | head -n1)
    w=1
    if [ "$TS_MODE" = "vram" ]; then
        # line looks like: "Vulkan0: <name> (24560 MiB, 23900 MiB free)"
        w=$(printf '%s' "$line" | grep -oE '\([0-9]+ MiB' | tail -n1 | tr -dc '0-9')
        [ -z "$w" ] && w=1
    fi
    DEVICES="${DEVICES:+$DEVICES,}$dev"
    SPLIT="${SPLIT:+$SPLIT,}$w"
    echo "gpu:${line}"
done

GPU_ARGS=(--device "$DEVICES")
if [ "$NGPU" -gt 1 ]; then
    GPU_ARGS+=(--split-mode layer --tensor-split "$SPLIT")
    echo "using ${NGPU} Vulkan devices: ${DEVICES} -> tensor-split ${SPLIT} (${TS_MODE})"
else
    echo "using 1 Vulkan device: ${DEVICES}"
fi

# --- server arguments ---
SERVER_ARGS=(
    -m "./${MODEL_FILE}"
    "${GPU_ARGS[@]}"
    -ngl 99
    -ot "\.ffn_(gate|up|down)_exps\.=CPU"
    -c 131072 -np 1 -fa on -ctk f16 -ctv f16
    --no-context-shift -b 2048 -ub 512
    -t "$GEN_THREADS" -tb "$BATCH_THREADS" --jinja --tools all --allow-unauthenticated-tools
    --host "$HOST" --port "$PORT"
)
# optional: export LLAMA_API_KEY=... to require a key on the endpoint
[ -n "${LLAMA_API_KEY:-}" ] && SERVER_ARGS+=(--api-key "$LLAMA_API_KEY")

# --- supervisor loop ---
# server runs in the background and we `wait` on it, so SIGTERM from
# `docker stop` interrupts the wait and gets forwarded instead of being deferred
CHILD=0
shutdown() {
    echo "shutting down"
    if [ "$CHILD" -ne 0 ]; then
        kill -TERM "$CHILD" 2>/dev/null
        wait "$CHILD"
    fi
    exit 0
}
trap shutdown INT TERM

BACKOFF=2
FAST_FAILS=0
MAX_FAST_FAILS=5

while true; do
    START=$(date +%s)

    "$LLAMA_BIN" "${SERVER_ARGS[@]}" &
    CHILD=$!
    wait "$CHILD"
    RC=$?
    CHILD=0

    RUNTIME=$(( $(date +%s) - START ))
    echo "llama-server exited rc=$RC after ${RUNTIME}s"

    # clean shutdown -> stop supervising
    [ "$RC" -eq 0 ] && break

    # a long run resets the backoff; repeated fast crashes mean a config error
    if [ "$RUNTIME" -ge 60 ]; then
        BACKOFF=2
        FAST_FAILS=0
    else
        FAST_FAILS=$(( FAST_FAILS + 1 ))
        if [ "$FAST_FAILS" -ge "$MAX_FAST_FAILS" ]; then
            echo "${MAX_FAST_FAILS} fast failures in a row, giving up"
            exit 1
        fi
    fi

    echo "restarting in ${BACKOFF}s ..."
    sleep "$BACKOFF" & wait $!          # interruptible by the trap

    if [ "$FAST_FAILS" -gt 0 ]; then
        BACKOFF=$(( BACKOFF * 2 ))
        [ "$BACKOFF" -gt 60 ] && BACKOFF=60
    fi
done
