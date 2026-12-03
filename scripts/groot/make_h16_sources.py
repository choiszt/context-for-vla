#!/usr/bin/env python3
"""Generate the source files of the GR00T 16-step checks and the base-model zero-shot (Context-for-VLA, 2026-10-04).

Every output is an EXISTING file with a few asserted substitutions (each must match exactly once, as
make_groot_probe.py does), written to scripts/groot/h16/ together with a unified diff against its source and
sources.json (source path + sha256, output sha256, substitutions). Nothing live is edited; the outputs only ship
inside new bundles:

  robocasa_eval.py         from runs/w1-eval-bundle-g16-v1/code (= the v12 reference bundle's runner). W1-mode server
                           identity check: action_horizon >= --replan-steps instead of == 10 (pi0.5 W1 servers, 10
                           rows / replan 5, pass as before). -> w1-eval-bundle-g16-rc16, w1-eval-bundle-g16-zs
  groot_policy_check.py    from runs/g16x-diag/groot-code-x16 (= scripts/groot). `check --allow-formalize-language`:
                           accept a checkpoint whose processor formalizes text (the N1.6 base); the processor check then
                           expects the formalized prompt in the chat template. Without the flag: unchanged. -> -zs
  w1_eval_probe_groot.sh   from runs/g16x-diag/groot-code-x16. Passes --allow-formalize-language to the policy check and
                           the server iff the staged run.json says "allow_formalize_language": true. -> -zs
  run_ladder_eval.py       from runs/g16lad-eval-bundle-v1/code.tar.gz. LADDER_EXEC_STEPS (env) = rows executed per
                           chunk; when set, any chunk with >= that many rows and 7 columns is accepted and the row records
                           exec_steps. Unset: byte-for-byte the old behaviour (10-row chunks, 5 executed).
                           -> runs/g16lad-eval-bundle-h16
  run_ladder_eval_groot.py from runs/g16lad-eval-bundle-v1/code.tar.gz. Identity check: action_horizon >= LADDER_EXEC_STEPS
                           when set (else == 10, as before). -> runs/g16lad-eval-bundle-h16
Usage (dev host): python3 scripts/groot/make_h16_sources.py [--out scripts/groot/h16]
"""
import os as _cvla_os  # release mirror: internal paths come from the environment (see README)
CVLA_ROOT = _cvla_os.environ.get('CVLA_ROOT', '/path/to/context-for-vla')
import argparse
import difflib
import hashlib
import io
import json
import pathlib
import tarfile

ROOT = pathlib.Path(('$CVLA_ROOT').replace("$CVLA_ROOT", CVLA_ROOT))
G16V1 = ROOT / 'runs/w1-eval-bundle-g16-v1/code'
X16 = ROOT / 'runs/g16x-diag/groot-code-x16'
LADV1 = ROOT / 'runs/g16lad-eval-bundle-v1/code.tar.gz'


def sha(b):
    return hashlib.sha256(b).hexdigest()


def substitute(text, subs, name):
    for old, new in subs:
        n = text.count(old)
        if n != 1:
            raise SystemExit('%s: substitution source found %d times (need exactly 1): %r' % (name, n, old[:120]))
        text = text.replace(old, new)
    return text


ROBOCASA_EVAL = [(
    '''        w1 = bool(ident.get("w1"))  # wave-1 server (serve_w1_policy.py): 10-step chunks, 256 tokens, no state
        if ident.get("action_horizon") != (10 if w1 else ro.ACTION_HORIZON) or ident.get("output_action_dim") != ro.ACTION_DIM:
            problems.append("action shape")
''',
    '''        w1 = bool(ident.get("w1"))  # wave-1 server (serve_w1_policy.py): 10-step chunks, 256 tokens, no state
        # 2026-10-04 GR00T 16-step variant (ships only in w1-eval-bundle-g16-rc16 / w1-eval-bundle-g16-zs): a W1-framed
        # server may serve more rows than pi0.5's 10; the runner executes the first --replan-steps rows of every chunk,
        # so any served horizon >= replan_steps works. pi0.5 W1 servers (10 rows, replan 5) pass exactly as before.
        horizon = ident.get("action_horizon")
        horizon_ok = (isinstance(horizon, int) and horizon >= max(1, int(a.replan_steps))) if w1 \\
            else horizon == ro.ACTION_HORIZON
        if not horizon_ok or ident.get("output_action_dim") != ro.ACTION_DIM:
            problems.append("action shape")
''')]

POLICY_CHECK = [
    ('''def processor_checks(ckpt, io, env, prompts):
''',
     '''def formalized(prompt):
    """Gr00tN1d6Processor with formalize_language=True: lower-case, then drop every non-word, non-space character."""
    import re
    return re.sub(r"[^\\w\\s]", "", prompt.lower())


def processor_checks(ckpt, io, env, prompts, allow_formalize=False):
'''),
    ('''    record('processor formalize_language is False', proc.formalize_language is False, proc.formalize_language)
''',
     '''    if allow_formalize:  # 2026-10-04: --allow-formalize-language (the N1.6 base checkpoint formalizes, as in pretraining)
        record('processor formalize_language %s (allowed: --allow-formalize-language)' % proc.formalize_language, True,
               proc.formalize_language)
    else:
        record('processor formalize_language is False', proc.formalize_language is False, proc.formalize_language)
'''),
    ('''        record('processor: prompt verbatim in the chat template (%d GR00T tokens)'
               % len(tokenizer(prompt, add_special_tokens=False)['input_ids']),
               prompt in text and len(out['vlm_content']['images']) == len(io.video), text[-200:])
''',
     '''        shown = formalized(prompt) if (allow_formalize and proc.formalize_language) else prompt
        record('processor: prompt %s in the chat template (%d GR00T tokens)'
               % ('formalized' if shown != prompt else 'verbatim', len(tokenizer(shown, add_special_tokens=False)['input_ids'])),
               shown in text and len(out['vlm_content']['images']) == len(io.video), text[-200:])
'''),
    ('''    problems = gp.checkpoint_problems(info, io)
''',
     '''    problems = gp.checkpoint_problems(info, io, allow_formalize=a.allow_formalize_language)
    if a.allow_formalize_language:
        record('formalize_language allowed (--allow-formalize-language): checkpoint processor value %s'
               % ((info.get('processor_config.json') or {}).get('processor_kwargs') or {}).get('formalize_language'), True, None)
'''),
    ('''                processor_checks(a.checkpoint, io, a.env, prompts)
''',
     '''                if a.allow_formalize_language:  # a real RoboCasa365 instruction (capitals, punctuation): exercises formalization
                    prompts.append(template_prompt(wp, a.env, wp.wd.canonical_condition(condition) if wp else condition,
                                                   'Start the toaster. Once the lever pops up, take the bread to the plate.',
                                                   'step 2 of 3; the cube was moved once'))
                processor_checks(a.checkpoint, io, a.env, prompts, allow_formalize=a.allow_formalize_language)
'''),
    ('''    c.add_argument('--processor', choices=['auto', 'require', 'off'], default='auto')
''',
     '''    c.add_argument('--processor', choices=['auto', 'require', 'off'], default='auto')
    c.add_argument('--allow-formalize-language', action='store_true',
                   help='accept a checkpoint whose processor formalizes text (N1.6 base zero-shot); default: refuse')
'''),
]

PROBE = [
    ('''if [[ "$DRYRUN" == 1 ]]; then STUB=(--stub-model noise); CHECK_PROC=off; else STUB=(--require-gpu); CHECK_PROC=require; fi
''',
     '''if [[ "$DRYRUN" == 1 ]]; then STUB=(--stub-model noise); CHECK_PROC=off; else STUB=(--require-gpu); CHECK_PROC=require; fi
# 2026-10-04 (w1-eval-bundle-g16-zs): a run.json with "allow_formalize_language": true (the N1.6 base zero-shot pseudo
# run) lets the policy check and the server accept a processor that formalizes text; every other run: unchanged.
FORMALIZE=()
if python3 -c 'import json, sys; sys.exit(0 if json.load(open(sys.argv[1])).get("allow_formalize_language") is True else 1)' \\
     "$LOCAL_ROOT/ckpt/run.json" 2>/dev/null; then FORMALIZE=(--allow-formalize-language); fi
'''),
    ('''    "${IO_ARGS[@]}" "${DONOR[@]}" --paligemma-tokenizer "$LOCAL_ROOT/cache/big_vision/paligemma_tokenizer.model" \\
    --processor "$CHECK_PROC" --out "$RUN_DIR/policy-check.json" > "$RUN_DIR/policy-check.log" 2>&1 \\
''',
     '''    "${IO_ARGS[@]}" "${DONOR[@]}" --paligemma-tokenizer "$LOCAL_ROOT/cache/big_vision/paligemma_tokenizer.model" \\
    --processor "$CHECK_PROC" "${FORMALIZE[@]}" --out "$RUN_DIR/policy-check.json" > "$RUN_DIR/policy-check.log" 2>&1 \\
'''),
    ('''  "${PROBE_ARGS[@]}" --port-file "$PORT_FILE" --instance-id "$INSTANCE" "${STUB[@]}" > "$RUN_DIR/policy-server.log" 2>&1 &
''',
     '''  "${PROBE_ARGS[@]}" "${FORMALIZE[@]}" --port-file "$PORT_FILE" --instance-id "$INSTANCE" "${STUB[@]}" > "$RUN_DIR/policy-server.log" 2>&1 &
'''),
]

LADDER = [
    ('''MAX_STEPS = {'libero_spatial': 220, 'libero_object': 280, 'libero_goal': 300, 'libero_10': 520}
''',
     '''MAX_STEPS = {'libero_spatial': 220, 'libero_object': 280, 'libero_goal': 300, 'libero_10': 520}
# 2026-10-04 GR00T 16-step LIBERO variant (bundle runs/g16lad-eval-bundle-h16 only): LADDER_EXEC_STEPS rows of every chunk
# are executed and any chunk with at least that many rows (7 columns) is accepted; unset = the old behaviour exactly
# (10-row chunks, first 5 executed).
EXEC_STEPS = int(os.environ['LADDER_EXEC_STEPS']) if os.environ.get('LADDER_EXEC_STEPS') else None
'''),
    ('''           'policy_calls': 0, 'producer_ms': 0.0, 'policy_wall_ms': 0.0}
''',
     '''           'policy_calls': 0, 'producer_ms': 0.0, 'policy_wall_ms': 0.0}
    if EXEC_STEPS is not None:
        row['exec_steps'] = EXEC_STEPS
'''),
    ('''                if action_chunk is None or action_chunk.shape != (10, 7) or not np.isfinite(action_chunk).all():
                    raise pilot.PilotError('Invalid action chunk')
                action_plan.extend(action_chunk[:5])
''',
     '''                bad_shape = (action_chunk.shape != (10, 7) if EXEC_STEPS is None else
                             (action_chunk.ndim != 2 or action_chunk.shape[1] != 7 or action_chunk.shape[0] < EXEC_STEPS)) \\
                    if action_chunk is not None else True
                if action_chunk is None or bad_shape or not np.isfinite(action_chunk).all():
                    raise pilot.PilotError('Invalid action chunk')
                action_plan.extend(action_chunk[:EXEC_STEPS or 5])
'''),
]

LADDER_GROOT = [
    ('''            or audit.get('discrete_state_input') is not False or audit.get('action_horizon') != 10
''',
     '''            or audit.get('discrete_state_input') is not False or not horizon_ok(audit.get('action_horizon'))
'''),
    ('''def connect(official, args):
''',
     '''def horizon_ok(horizon):
    """2026-10-04 (bundle runs/g16lad-eval-bundle-h16): with LADDER_EXEC_STEPS set, any served horizon >= the executed rows;
    otherwise the old check (10 rows)."""
    exec_steps = getattr(rle, 'EXEC_STEPS', None)
    return horizon == 10 if exec_steps is None else (isinstance(horizon, int) and horizon >= exec_steps)


def connect(official, args):
'''),
]


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('--out', type=pathlib.Path, default=ROOT / 'scripts/groot/h16')
    a = p.parse_args()
    with tarfile.open(LADV1, 'r:gz') as tf:
        ladder = {n: tf.extractfile(n).read() for n in ('scripts/run_ladder_eval.py', 'scripts/groot/run_ladder_eval_groot.py',
                                                         'scripts/groot/groot_policy.py')}
    jobs = [
        ('robocasa_eval.py', (G16V1 / 'robocasa_eval.py').read_bytes(), str(G16V1 / 'robocasa_eval.py'), ROBOCASA_EVAL),
        ('groot_policy_check.py', (X16 / 'groot_policy_check.py').read_bytes(), str(X16 / 'groot_policy_check.py'),
         POLICY_CHECK),
        ('w1_eval_probe_groot.sh', (X16 / 'w1_eval_probe_groot.sh').read_bytes(), str(X16 / 'w1_eval_probe_groot.sh'), PROBE),
        ('run_ladder_eval.py', ladder['scripts/run_ladder_eval.py'], '%s:scripts/run_ladder_eval.py' % LADV1, LADDER),
        ('run_ladder_eval_groot.py', ladder['scripts/groot/run_ladder_eval_groot.py'],
         '%s:scripts/groot/run_ladder_eval_groot.py' % LADV1, LADDER_GROOT),
    ]
    a.out.mkdir(parents=True, exist_ok=True)
    record = {'generator': pathlib.Path(__file__).name, 'files': {}}
    for name, src, origin, subs in jobs:
        old = src.decode()
        new = substitute(old, subs, name)
        (a.out / name).write_text(new)
        if name.endswith('.sh'):
            (a.out / name).chmod(0o755)
        diff = ''.join(difflib.unified_diff(old.splitlines(True), new.splitlines(True), fromfile='a/' + name,
                                            tofile='b/' + name))
        (a.out / (name + '.diff')).write_text(diff)
        record['files'][name] = {'source': origin, 'source_sha256': sha(src), 'sha256': sha(new.encode()),
                                 'substitutions': len(subs)}
    # the ladder bundle's groot_policy.py must be the scripts/groot one the x16 copy was derived from (only SERVED_HORIZON)
    x16 = (X16 / 'groot_policy.py').read_bytes()
    record['ladder_groot_policy_v1_sha256'] = sha(ladder['scripts/groot/groot_policy.py'])
    record['x16_groot_policy_sha256'] = sha(x16)
    v1_lines, x16_lines = ladder['scripts/groot/groot_policy.py'].decode().splitlines(), x16.decode().splitlines()
    changed = [(i, a_, b_) for i, (a_, b_) in enumerate(zip(v1_lines, x16_lines)) if a_ != b_]
    record['x16_vs_ladder_v1_groot_policy'] = {'same_length': len(v1_lines) == len(x16_lines), 'changed_lines': changed}
    if len(v1_lines) != len(x16_lines) or len(changed) != 1 or not changed[0][2].startswith('SERVED_HORIZON = 16'):
        raise SystemExit('x16 groot_policy.py is not the ladder v1 copy + SERVED_HORIZON 16: %s' % changed[:3])
    (a.out / 'sources.json').write_text(json.dumps(record, indent=1) + '\n')
    print(json.dumps(record, indent=1))


if __name__ == '__main__':
    main()
