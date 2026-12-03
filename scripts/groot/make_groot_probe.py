#!/usr/bin/env python3
"""Derive the GR00T eval probe (w1_eval_probe_groot.sh) from the pi0.5 W1 probe by exact, asserted substitutions.

Only the policy side changes (runtime, preflight, no-weights check, server command); staging inputs, EGL preflight,
runner commands, stall watchdog, restarts, summaries and exit codes are byte-identical to the base probe. Every
substitution must match exactly once, so a changed base probe fails loudly instead of producing a silently wrong
variant. Usage: make_groot_probe.py BASE_PROBE OUT   (base: scripts/w1/w1_eval_probe.sh, sha256 f12b5833... on
2026-10-03; record the base hash in the bundle).
"""
import hashlib
import pathlib
import sys

SUBS = [
    # 1. header
    ('''#!/usr/bin/env bash
# Wave-1 evaluation shard probe (one GPU): W1 policy server + K runners over one run x checkpoint x condition x
''', '''#!/usr/bin/env bash
# GR00T N1.6 variant of the W1 evaluation shard probe (scripts/groot/EVAL_DESIGN.md; generated from
# scripts/w1/w1_eval_probe.sh by scripts/groot/make_groot_probe.py -- only the policy side differs): the GR00T server
# (serve_groot_policy.py, GR00T runtime W1E_GROOT_PY) replaces serve_w1_policy.py; runners, EGL preflight, stall
# watchdog, restarts, summaries and exit codes are those of the base probe. GR00T runtime: W1E_GROOT_PY (default
# /tmp/context-vla-groot-n16-20261003/venv/bin/python, unpacked by the worker from the bundle's 'policy' runtime),
# W1E_GROOT_PYLIB (extra sys.path for the server, e.g. code/pylib-groot with websockets), io spec: ckpt/<step>/groot-io.json,
# else code/groot_io_<env>.json, else the built-in default. Dry runs (W1E_CPU_DRYRUN=1) use a stub GR00T.
# Base description follows.
# Wave-1 evaluation shard probe (one GPU): W1 policy server + K runners over one run x checkpoint x condition x
'''),
    # 2. runtime paths
    ('''POL=/tmp/context-vla-runtime-20260918/policy/bin/python
''', '''POL=/tmp/context-vla-runtime-20260918/policy/bin/python  # unused by the GR00T probe (kept for the base layout)
GROOT_PY=${W1E_GROOT_PY:-/tmp/context-vla-groot-n16-20261003/venv/bin/python}
'''),
    # 3. staged inputs
    ('''for f in "$CODE/serve_w1_policy.py" "$CODE/w1_policy.py" "$CODE/w1_data.py" "$CODE/w1_policy_check.py" \\
         "$CKPT/assets" "$LOCAL_ROOT/ckpt/run.json" "$LOCAL_ROOT/cache/big_vision/paligemma_tokenizer.model" \\
         "$OPENPI/src/openpi/__init__.py" "$OPENPI/packages/openpi-client/src/openpi_client/__init__.py" "$POL" \\
         "$SIMRT/env.sh"; do
  [[ -e "$f" ]] || fail 4 "missing $f"
done
[[ "$DRYRUN" == 1 || -f "$CKPT/params/_METADATA" ]] || fail 4 "checkpoint params missing: $CKPT"
''', '''if [[ "$DRYRUN" == 1 && ! -x "$GROOT_PY" ]]; then GROOT_PY=$POL; fi  # dry run: the stub server needs no GR00T runtime
GROOT_PYLIB=${W1E_GROOT_PYLIB:-$CODE/pylib-groot}
for f in "$CODE/serve_groot_policy.py" "$CODE/groot_policy.py" "$CODE/groot_policy_check.py" "$CODE/w1_policy.py" \\
         "$CODE/w1_data.py" "$CKPT/config.json" "$CKPT/processor_config.json" "$CKPT/statistics.json" \\
         "$LOCAL_ROOT/ckpt/run.json" "$LOCAL_ROOT/cache/big_vision/paligemma_tokenizer.model" \\
         "$OPENPI/src/openpi/__init__.py" "$OPENPI/packages/openpi-client/src/openpi_client/__init__.py" "$GROOT_PY" \\
         "$SIMRT/env.sh"; do
  [[ -e "$f" ]] || fail 4 "missing $f"
done
IO_ARGS=()
if [[ -f "$CKPT/groot-io.json" ]]; then IO_ARGS=(--io-spec "$CKPT/groot-io.json")
elif [[ -f "$CODE/groot_io_$W1E_ENV.json" ]]; then IO_ARGS=(--io-spec "$CODE/groot_io_$W1E_ENV.json"); fi
'''),
    # 4. policy-process environment
    ('''policy_env() {
  env -u VIRTUAL_ENV LD_LIBRARY_PATH="$POLICY_LD" XLA_PYTHON_CLIENT_PREALLOCATE=false \\
    XLA_PYTHON_CLIENT_MEM_FRACTION="${W1E_XLA_MEM_FRACTION:-0.5}" OPENPI_DATA_HOME="$LOCAL_ROOT/cache" \\
    PYTHONPATH="$OPENPI/src:$OPENPI/packages/openpi-client/src:$CODE" PYTHONDONTWRITEBYTECODE=1 "$@"
}
if [[ "$DRYRUN" == 1 ]]; then export JAX_PLATFORMS=cpu; STUB=(--stub-model noise); else STUB=(--require-gpu); fi
# XLA command buffers (CUDA graphs) off for every policy process unless W1E_XLA_COMMAND_BUFFER=default
CB_FLAG=--xla_gpu_enable_command_buffer
if [[ "${W1E_XLA_COMMAND_BUFFER:-disabled}" == disabled ]]; then
  if [[ " ${XLA_FLAGS:-} " == *" $CB_FLAG"* ]]; then
    [[ " ${XLA_FLAGS:-} " == *" $CB_FLAG= "* ]] || fail 4 "XLA_FLAGS already sets $CB_FLAG to something else"
  else
    export XLA_FLAGS="${XLA_FLAGS:+$XLA_FLAGS }$CB_FLAG="
  fi
  STUB+=(--require-command-buffer-disabled)
fi
''', '''# GR00T (torch) policy processes: offline Hugging Face (the Eagle backbone/processor ship inside the gr00t package),
# no JAX/XLA settings (W1E_XLA_* are ignored), one assigned GPU, the server's sys.path gets $GROOT_PYLIB.
policy_env() {
  env -u VIRTUAL_ENV LD_LIBRARY_PATH="$POLICY_LD" HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 TOKENIZERS_PARALLELISM=false \\
    OMP_NUM_THREADS=4 PYTHONPATH="$OPENPI/src:$OPENPI/packages/openpi-client/src:$CODE:$GROOT_PYLIB" \\
    PYTHONDONTWRITEBYTECODE=1 "$@"
}
if [[ "$DRYRUN" == 1 ]]; then STUB=(--stub-model noise); CHECK_PROC=off; else STUB=(--require-gpu); CHECK_PROC=require; fi
'''),
    # 5. preflight + no-weights check
    ('''policy_env timeout 300 "$POL" -c 'import jax, os, openpi, openpi_client; d=jax.devices(); assert any(x.platform=="gpu" for x in d) or os.environ.get("W1E_CPU_DRYRUN")=="1", d; print("JAX_DEVICES", d, openpi.__file__, flush=True)' \\
  || fail 4 "policy runtime preflight"
DONOR=()
if [[ "${W1E_PROBE:-}" == wrong ]]; then DONOR=(--donor-release "$LOCAL_ROOT/donor/$W1E_ENV"); fi
if [[ "${W1E_POLICY_CHECK:-1}" == 1 ]]; then
  policy_env timeout 900 "$POL" "$CODE/w1_policy_check.py" check --openpi-root "$OPENPI" --checkpoint "$CKPT" \\
    --run-json "$LOCAL_ROOT/ckpt/run.json" --step "$W1E_STEP" --env "$W1E_ENV" --fixture "$LOCAL_ROOT/fixture/w1-policy-fixture" \\
    "${DONOR[@]}" --out "$RUN_DIR/policy-check.json" > "$RUN_DIR/policy-check.log" 2>&1 \\
    || { tail -20 "$RUN_DIR/policy-check.log"; fail 4 "no-weights policy check failed (policy-check.json)"; }
  log "policy check passed"
fi
''', '''policy_env timeout 300 "$GROOT_PY" -c 'import os, sys, openpi_client, websockets, msgpack
from openpi.serving import websocket_policy_server
if os.environ.get("W1E_CPU_DRYRUN") != "1":
    import torch, gr00t, flash_attn
    assert torch.cuda.is_available(), "torch sees no GPU"
    print("TORCH_DEVICES", torch.cuda.device_count(), torch.cuda.get_device_name(0), torch.__version__, gr00t.__file__, flush=True)
print("GROOT_RUNTIME", sys.version.split()[0], websockets.__version__, openpi_client.__file__, flush=True)' \\
  || fail 4 "policy runtime preflight"
DONOR=()
if [[ "${W1E_PROBE:-}" == wrong ]]; then DONOR=(--donor-release "$LOCAL_ROOT/donor/$W1E_ENV"); fi
if [[ "${W1E_POLICY_CHECK:-1}" == 1 ]]; then
  policy_env timeout 900 "$GROOT_PY" "$CODE/groot_policy_check.py" check --checkpoint "$CKPT" \\
    --run-json "$LOCAL_ROOT/ckpt/run.json" --step "$W1E_STEP" --env "$W1E_ENV" --condition "$W1E_SERVE_CONDITION" \\
    "${IO_ARGS[@]}" "${DONOR[@]}" --paligemma-tokenizer "$LOCAL_ROOT/cache/big_vision/paligemma_tokenizer.model" \\
    --processor "$CHECK_PROC" --out "$RUN_DIR/policy-check.json" > "$RUN_DIR/policy-check.log" 2>&1 \\
    || { tail -20 "$RUN_DIR/policy-check.log"; fail 4 "no-weights policy check failed (policy-check.json)"; }
  log "policy check passed"
fi
'''),
    # 6. server command
    ('''env -u VIRTUAL_ENV LD_LIBRARY_PATH="$POLICY_LD" XLA_PYTHON_CLIENT_PREALLOCATE=false \\
  XLA_PYTHON_CLIENT_MEM_FRACTION="${W1E_XLA_MEM_FRACTION:-0.5}" OPENPI_DATA_HOME="$LOCAL_ROOT/cache" \\
  PYTHONDONTWRITEBYTECODE=1 "$POL" -u "$CODE/serve_w1_policy.py" --openpi-root "$OPENPI" --checkpoint "$CKPT" \\
  --run-json "$LOCAL_ROOT/ckpt/run.json" --step "$W1E_STEP" --env "$W1E_ENV" --condition "$W1E_SERVE_CONDITION" \\
  "${PROBE_ARGS[@]}" --port-file "$PORT_FILE" --instance-id "$INSTANCE" "${STUB[@]}" > "$RUN_DIR/policy-server.log" 2>&1 &
''', '''env -u VIRTUAL_ENV LD_LIBRARY_PATH="$POLICY_LD" HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 TOKENIZERS_PARALLELISM=false \\
  OMP_NUM_THREADS=4 PYTHONDONTWRITEBYTECODE=1 "$GROOT_PY" -u "$CODE/serve_groot_policy.py" --openpi-root "$OPENPI" \\
  --checkpoint "$CKPT" --run-json "$LOCAL_ROOT/ckpt/run.json" --step "$W1E_STEP" --env "$W1E_ENV" \\
  --condition "$W1E_SERVE_CONDITION" "${IO_ARGS[@]}" --pylib "$GROOT_PYLIB" \\
  --paligemma-tokenizer "$LOCAL_ROOT/cache/big_vision/paligemma_tokenizer.model" \\
  "${PROBE_ARGS[@]}" --port-file "$PORT_FILE" --instance-id "$INSTANCE" "${STUB[@]}" > "$RUN_DIR/policy-server.log" 2>&1 &
'''),
]


def main():
    base, out = pathlib.Path(sys.argv[1]), pathlib.Path(sys.argv[2])
    text = base.read_text()
    for old, new in SUBS:
        n = text.count(old)
        if n != 1:
            raise SystemExit('base probe changed: substitution matched %d times:\n%s' % (n, old[:300]))
        text = text.replace(old, new)
    out.write_text(text)
    print('%s <- %s (base sha256 %s, %d substitutions)' % (out, base, hashlib.sha256(base.read_bytes()).hexdigest()[:16],
                                                          len(SUBS)))


if __name__ == '__main__':
    main()
