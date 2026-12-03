#!/usr/bin/env python3
"""Shadow query (2026-10-11, stage-1 closure P1-1a): patch a probe bundle's eval probe (scripts/probe.sh of
w1-eval-bundle-w4rp-d100 / -d025, i.e. scripts/w1/w1_eval_probe.sh as frozen in w1-eval-bundle-v2 / -v6).

Adds one opt-in block (W1E_SHADOW=1); with W1E_SHADOW unset or 0 the probe behaves exactly as the input file:
  * after the executed server is ready: no-weights policy check of ckpt-shadow/<W1E_SHADOW_STEP> against
    fixture-shadow/w1-policy-fixture (the shadow run's own subset fixture), then a second serve_w1_policy.py on the same
    GPU (port file ports/shadow.json, its own instance id, log policy-server-shadow.log), ready before any runner;
  * XLA memory caps: W1E_XLA_MEM_FRACTION for the executed server (as before) and W1E_SHADOW_XLA_MEM_FRACTION for the
    shadow (both with XLA_PYTHON_CLIENT_PREALLOCATE=false);
  * RoboCasa runners get --shadow-port-file/--shadow-server-pid/--shadow-expect-instance[/--shadow-expect-run];
  * shadow-resources.csv: every 30 s the container memory (cgroup), total RSS, both servers' RSS, GPU memory and
    utilization;
  * cleanup stops the shadow server and the sampler; a shadow server that died counts like a lost executed server
    (exit 3 unless a worse code applies).
Only for RoboCasa own units (W1E_PROBE empty); anything else with W1E_SHADOW=1 fails with exit 4.

Usage: python3 patch_probe_shadow.py IN.sh OUT.sh
"""
import sys

BLOCK = r'''
# 3b. shadow query (2026-10-11, stage-1 closure P1-1a; scripts/w1/patches/patch_probe_shadow.py). W1E_SHADOW=1: a
#   second W1 server on this GPU serves ckpt-shadow/<W1E_SHADOW_STEP> (ckpt-shadow/run.json; no-weights check against
#   fixture-shadow/); the runners send it every request of the executed server and log its chunks, never execute
#   them. Unset or 0: nothing here runs and the runners get no shadow flags.
if [[ "${W1E_SHADOW:-0}" == 1 ]]; then
  [[ "$W1E_ENV" == robocasa && -z "${W1E_PROBE:-}" ]] || fail 4 "shadow query: RoboCasa own units only"
  SSTEP=${W1E_SHADOW_STEP:?W1E_SHADOW_STEP}
  SCKPT=$LOCAL_ROOT/ckpt-shadow/$SSTEP
  for f in "$SCKPT/assets" "$LOCAL_ROOT/ckpt-shadow/run.json" "$LOCAL_ROOT/fixture-shadow/w1-policy-fixture.json"; do
    [[ -e "$f" ]] || fail 4 "missing $f"
  done
  [[ "$DRYRUN" == 1 || -f "$SCKPT/params/_METADATA" ]] || fail 4 "shadow checkpoint params missing: $SCKPT"
  SFRAC=${W1E_SHADOW_XLA_MEM_FRACTION:-${W1E_XLA_MEM_FRACTION:-0.5}}
  if [[ "${W1E_POLICY_CHECK:-1}" == 1 ]]; then
    env -u VIRTUAL_ENV LD_LIBRARY_PATH="$POLICY_LD" XLA_PYTHON_CLIENT_PREALLOCATE=false \
      XLA_PYTHON_CLIENT_MEM_FRACTION="$SFRAC" OPENPI_DATA_HOME="$LOCAL_ROOT/cache" \
      PYTHONPATH="$OPENPI/src:$OPENPI/packages/openpi-client/src:$CODE" PYTHONDONTWRITEBYTECODE=1 \
      timeout 900 "$POL" "$CODE/w1_policy_check.py" check --openpi-root "$OPENPI" --checkpoint "$SCKPT" \
      --run-json "$LOCAL_ROOT/ckpt-shadow/run.json" --step "$SSTEP" --env "$W1E_ENV" \
      --fixture "$LOCAL_ROOT/fixture-shadow/w1-policy-fixture" --out "$RUN_DIR/policy-check-shadow.json" \
      > "$RUN_DIR/policy-check-shadow.log" 2>&1 \
      || { tail -20 "$RUN_DIR/policy-check-shadow.log"; fail 4 "shadow no-weights policy check failed (policy-check-shadow.json)"; }
    log "shadow policy check passed"
  fi
  SINSTANCE="$SHARD-$(basename "$RUN_DIR")-shadow-$(cat /proc/sys/kernel/random/uuid)"
  SPORT_FILE="$LOCAL_ROOT/ports/shadow.json"
  rm -f "$SPORT_FILE"
  status -1 loading_shadow_policy
  env -u VIRTUAL_ENV LD_LIBRARY_PATH="$POLICY_LD" XLA_PYTHON_CLIENT_PREALLOCATE=false \
    XLA_PYTHON_CLIENT_MEM_FRACTION="$SFRAC" OPENPI_DATA_HOME="$LOCAL_ROOT/cache" \
    PYTHONDONTWRITEBYTECODE=1 "$POL" -u "$CODE/serve_w1_policy.py" --openpi-root "$OPENPI" --checkpoint "$SCKPT" \
    --run-json "$LOCAL_ROOT/ckpt-shadow/run.json" --step "$SSTEP" --env "$W1E_ENV" --condition "$W1E_SERVE_CONDITION" \
    --port-file "$SPORT_FILE" --instance-id "$SINSTANCE" "${STUB[@]}" > "$RUN_DIR/policy-server-shadow.log" 2>&1 &
  SHADOW_PID=$!
  for ((i = 0; i < ${W1E_SERVER_TIMEOUT:-900} / 5; i++)); do
    [[ -s "$SPORT_FILE" ]] && break
    kill -0 "$SHADOW_PID" 2>/dev/null || { tail -20 "$RUN_DIR/policy-server-shadow.log"; fail 3 "shadow policy server exited during startup"; }
    sleep 5
  done
  [[ -s "$SPORT_FILE" ]] || fail 3 "shadow policy server not ready in time"
  log "shadow server ready after $(( $(date +%s) - START ))s (XLA fractions ${W1E_XLA_MEM_FRACTION:-0.5}/$SFRAC): $(cat "$SPORT_FILE")"
  SHADOW_ARGS=(--shadow-port-file "$SPORT_FILE" --shadow-server-pid "$SHADOW_PID" --shadow-expect-instance "$SINSTANCE")
  if [[ -n "${W1E_SHADOW_RUN:-}" ]]; then SHADOW_ARGS+=(--shadow-expect-run "$W1E_SHADOW_RUN"); fi
  (  # resources every 30 s: container memory, total RSS, both servers' RSS (KiB), GPU memory (MiB) and utilization
    echo "unix,cgroup_mem_bytes,total_rss_kib,server_rss_kib,shadow_rss_kib,gpu_mem_used_mib,gpu_util_pct"
    while true; do
      cg=$(cat /sys/fs/cgroup/memory.current 2>/dev/null || cat /sys/fs/cgroup/memory/memory.usage_in_bytes 2>/dev/null)
      tot=$(ps -eo rss= 2>/dev/null | awk '{s += $1} END {print s}')
      srss=$(awk '/^VmRSS:/{print $2}' "/proc/$SERVER_PID/status" 2>/dev/null)
      shrss=$(awk '/^VmRSS:/{print $2}' "/proc/$SHADOW_PID/status" 2>/dev/null)
      gpu=$(nvidia-smi --query-gpu=memory.used,utilization.gpu --format=csv,noheader,nounits 2>/dev/null | head -1 | tr -d ' ')
      echo "$(date +%s),${cg:-},${tot:-},${srss:-},${shrss:-},${gpu:-,}"
      sleep 30
    done
  ) > "$RUN_DIR/shadow-resources.csv" 2>/dev/null &
  SAMPLER_PID=$!
fi
'''

REPLACEMENTS = [
    ('SERVER_PID=\nRUNNER_PIDS=()\n',
     'SERVER_PID=\nRUNNER_PIDS=()\nSHADOW_PID=\nSAMPLER_PID=\nSHADOW_ARGS=()  # shadow query (W1E_SHADOW=1, section 3b)\n'),
    ('    kill -9 "$SERVER_PID" 2>/dev/null\n  fi\n}\n',
     '    kill -9 "$SERVER_PID" 2>/dev/null\n  fi\n'
     '  if [[ -n "${SAMPLER_PID:-}" ]]; then pkill -P "$SAMPLER_PID" 2>/dev/null; kill "$SAMPLER_PID" 2>/dev/null; fi\n'
     '  if [[ -n "${SHADOW_PID:-}" ]]; then  # shadow query\n'
     '    kill "$SHADOW_PID" 2>/dev/null\n'
     '    for _ in $(seq 30); do kill -0 "$SHADOW_PID" 2>/dev/null || break; sleep 1; done\n'
     '    kill -9 "$SHADOW_PID" 2>/dev/null\n'
     '  fi\n}\n'),
    ('log "server ready after $(( $(date +%s) - START ))s: $(cat "$PORT_FILE")"\n',
     'log "server ready after $(( $(date +%s) - START ))s: $(cat "$PORT_FILE")"\n' + BLOCK),
    ('--est-step-s "${W1E_EST_STEP_S:-0.1}" "${N_ARGS[@]}" "${EXTRA[@]}" \\\n',
     '--est-step-s "${W1E_EST_STEP_S:-0.1}" "${N_ARGS[@]}" "${EXTRA[@]}" "${SHADOW_ARGS[@]}" \\\n'),
    ('kill -0 "$SERVER_PID" 2>/dev/null || SERVER_GONE=1\n',
     'kill -0 "$SERVER_PID" 2>/dev/null || SERVER_GONE=1\n'
     'if [[ -n "$SHADOW_PID" ]]; then kill -0 "$SHADOW_PID" 2>/dev/null || SERVER_GONE=1; fi  # shadow query\n'),
]


def patch(text):
    for old, new in REPLACEMENTS:
        if text.count(old) != 1:
            raise SystemExit('patch anchor found %d times: %r' % (text.count(old), old[:80]))
        text = text.replace(old, new)
    return text


def main():
    src, dst = sys.argv[1], sys.argv[2]
    text = patch(open(src).read())
    open(dst, 'w').write(text)
    print('patched', src, '->', dst)


if __name__ == '__main__':
    main()
