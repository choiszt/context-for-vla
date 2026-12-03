#!/usr/bin/env python3
"""pi0.5 token lengths of the RoboMME C[0,9] (I+Prop) table (Context-for-VLA, 2026-11-16): every string of
prompts-I+Prop.json counted with w1_data.token_count (= openpi PaligemmaTokenizer.tokenize, the pinned
cache/big_vision/paligemma_tokenizer.model), unique strings and frame-weighted over every row of prompts-I+Prop.npy,
against the pi0.5 default cap 120 (= the release run_max_token_len). Writes logs/iprop-20261116/tokens/pi05.json.
  /tmp/context-vla-runtime-20260918/policy/bin/python scripts/iprop1116/iprop_tokens_pi05.py
"""
import os as _cvla_os  # release mirror: internal paths come from the environment (see README)
CVLA_ROOT = _cvla_os.environ.get('CVLA_ROOT', '/path/to/context-for-vla')
import hashlib
import json
from pathlib import Path
import socket
import sys

import numpy as np
import sentencepiece

ROOT = Path(('$CVLA_ROOT').replace("$CVLA_ROOT", CVLA_ROOT))
sys.path.insert(0, str(ROOT / 'scripts/w1'))
import w1_data as wd  # noqa: E402

REL = ROOT / 'datasets/iprop-robomme-text-20261116'
TOK = ROOT / 'cache/big_vision/paligemma_tokenizer.model'
CAP = 120
OUT = ROOT / 'logs/iprop-20261116/tokens/pi05.json'

raw = TOK.read_bytes()
sp = sentencepiece.SentencePieceProcessor(model_proto=raw)
strings = json.loads((REL / 'prompts-I+Prop.json').read_text())
index = np.load(REL / 'prompts-I+Prop.npy')
lens = np.array([wd.token_count(sp, s) for s in strings], np.int64)
per_row = lens[np.asarray(index, np.int64)]
m = json.loads((REL / 'manifest.json').read_text())
rec = {'tool': 'iprop-pi05-token-lengths-v1', 'host': socket.gethostname(), 'release': REL.name,
       'manifest_sha256': hashlib.sha256((REL / 'manifest.json').read_bytes()).hexdigest(),
       'tokenizer': str(TOK), 'tokenizer_sha256': hashlib.sha256(raw).hexdigest(),
       'unit': 'w1_data.token_count (openpi PaligemmaTokenizer.tokenize for pi0.5, no discrete state)',
       'unique_strings': len(strings), 'unique_max': int(lens.max()), 'unique_min': int(lens.min()),
       'unique_argmax_text': strings[int(lens.argmax())],
       'rows': int(len(per_row)), 'rows_max': int(per_row.max()), 'rows_p50': float(np.percentile(per_row, 50)),
       'rows_p99': float(np.percentile(per_row, 99)), 'rows_mean': round(float(per_row.mean()), 2),
       'cap': CAP, 'release_run_max_token_len': (m.get('run_max_token_len') or {}).get('I+Prop'),
       'release_token_audit_max': ((m.get('token_audit') or {}).get('I+Prop') or {}).get('max_tokens'),
       'over_cap_strings': int((lens > CAP).sum())}
rec['fits'] = rec['over_cap_strings'] == 0 and rec['unique_max'] <= CAP
OUT.parent.mkdir(parents=True, exist_ok=True)
OUT.write_text(json.dumps(rec, indent=1) + '\n')
print(json.dumps(rec))
print('IPROP_PI05_TOKENS_%s max %d cap %d' % ('FIT' if rec['fits'] else 'OVER', rec['unique_max'], CAP))
