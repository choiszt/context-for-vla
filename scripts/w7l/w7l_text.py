"""RoboMME lengthened text (training and evaluation): the same facts written longer, and padding without information.

Pure text transforms of the RoboMME I+PM / N prompts that scripts/w1/robomme_context.py already produces (offline: the
W1 release tables; online: the eval runner's live fields). One function per condition, used unchanged by the release
builder (training text), the in-job training checks, the evaluation runner and the replay
audit, so training and evaluation text are the same bytes for the same (instruction, progress, memory).

Conditions (code id -> slug; every one keeps the 3-line I+PM layout "instruction / progress: .. / memory: ..", so the
servers' template audit of I+PM / N applies):
  (I+PM-x2 = C[0,5,6,7]_F[P2,L2], I+PM-x4 = C[0,5,6,7]_F[P2,L4], I+PM-fact1k = C[0,5,6,7]_F[P2,Lpad],
   N-fact1k = C[0]_F[Lpad]; the 'none1k' blocks are the dropped equal-length none-filling control.)
  I+PM-x2      IPMx2      Dense x2: every progress / memory item of the I+PM prompt replaced by a checked rewrite of
  I+PM-x4      IPMx4      its slot template (rewrites by an LLM, Qwen3.8-27B, decoded back to the same
                          facts; items re-joined with '; and ' / '; and also, '), about 2x / 4x the item tokens
  N-none1k     Nnone1k    N, then ' none' x P[task]                                   (length, no information)
  I+PM-none1k  IPMnone1k  I+PM, then the same ' none' x P[task] block                 (the same block appended)
  N-fact1k     Nfact1k    N, then ' ; ' + true, decision-irrelevant setup facts fitted to P[task] tokens
  I+PM-fact1k  IPMfact1k  I+PM, then the same fact block
  P[task] = 1024 - null_template[task].target_tokens (the W1 N target = the task's longest I+PM, pi0.5 whole-prompt
  tokens incl. BOS and the trailing newline token), so N + block is 1,024 tokens and I+PM + block <= 1,024 (+3 in the
  worst-case online prompt).

Dense selection, per prompt (the rule verify_assemble.py used for the '.mix' tables, extended by the rule fallback):
  for the LLM table styles s0, s1, s2, then the rule (no-LLM) table styles s0, s1, s2 of the model family:
    caption_slots.expand_fields (lookup + fill, no tokenizer); the decode check caption_slots.compare_facts on every
    field (coordinates, numbers, colours, number words, directions, entities, status, negation must equal the
    original's); the length rule caption_slots.within(sum of rewritten field tokens, ratio x sum of original field
    tokens) in the family's own tokenizer (fragment counts as the caption tables: PaliGemma pieces of the cleaned
    text without BOS; Eagle tokens without special tokens);
  the first variant that passes is used. Unchecked last resorts (never in the released training text, logged online):
  'rule.s0!' (rule.s0 expansion without the checks) and 'rule-generic' (a unit whose template is in no table gets the
  rule.s0 frame plan nearest its length need).

Padding blocks come from scripts/s2/s2_padding.Padder (the s2p test-time probes' generator, vendored) with one
constant generator key PAD_KEY for every task and episode: the block depends only on (type, amount), never on the
episode, so it cannot act as an episode identifier during training. FACTS are true for every RoboMME task and episode
and avoid numbers, colours, directions, counts and task words (s2_padding.FACTS; checked again by the release builder
against every word of the released RoboMME prompts).

Standard library only at import (caption_slots / s2_padding are stdlib); sentencepiece (PaliGemma) or tokenizers /
transformers (Eagle) are needed only by the counters. Python >= 3.9.
"""
from __future__ import annotations

import hashlib
import json
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
for _d in (HERE / 'vendor', HERE):  # a vendor/ copy next to this module, or the module's own directory
    if (_d / 'caption_slots.py').is_file() and (_d / 's2_padding.py').is_file():
        if str(_d) not in sys.path:
            sys.path.insert(0, str(_d))
        break
import caption_slots as cs  # noqa: E402
import s2_padding as s2  # noqa: E402

VERSION = 'w7l-text-v1'
ENV = 'robomme'
BASE_PM = 'I+PM'
LLM_MODEL = 'qwen3.8-27b'
STYLES = ('s0', 's1', 's2')
FAMILIES = ('paligemma', 'eagle')
TARGET_TOKENS = 1024                 # pi0.5 whole-prompt tokens of N + padding block
PAD_KEY = ('w7l-pad-1k', 0)          # constant (task, episode) key of the s2 generator: one fact order for every frame
PAD_TYPES = ('none', 'fact')
CONDITIONS = {
    'I+PM-x2': {'slug': 'IPMx2', 'kind': 'dense', 'base': 'I+PM', 'length': 'x2',
                'paper': 'L3.0(P+M2)-Dense×2'},
    'I+PM-x4': {'slug': 'IPMx4', 'kind': 'dense', 'base': 'I+PM', 'length': 'x4',
                'paper': 'L3.0(P+M2)-Dense×4'},
    'N-none1k': {'slug': 'Nnone1k', 'kind': 'pad', 'base': 'N', 'pad': 'none',
                 'paper': 'L0∅(P+M)-Pad1k(none)'},
    'I+PM-none1k': {'slug': 'IPMnone1k', 'kind': 'pad', 'base': 'I+PM', 'pad': 'none',
                    'paper': 'L3.0(P+M2)-Pad1k(none)'},
    'N-fact1k': {'slug': 'Nfact1k', 'kind': 'pad', 'base': 'N', 'pad': 'fact',
                 'paper': 'L0∅(P+M)-Pad1k(fact)'},
    'I+PM-fact1k': {'slug': 'IPMfact1k', 'kind': 'pad', 'base': 'I+PM', 'pad': 'fact',
                    'paper': 'L3.0(P+M2)-Pad1k(fact)'},
}
W7L_CONDITIONS = tuple(CONDITIONS)
DENSE_CONDITIONS = tuple(c for c, v in CONDITIONS.items() if v['kind'] == 'dense')
PAD_CONDITIONS = tuple(c for c, v in CONDITIONS.items() if v['kind'] == 'pad')
N_BASED = tuple(c for c, v in CONDITIONS.items() if v['base'] == 'N')
SLUGS = {c: v['slug'] for c, v in CONDITIONS.items()}
FIELDS = {c: ['progress', 'memory'] for c in CONDITIONS}
TABLES_DIR = 'w7l-tables'            # the table directory of the text release
PAD_FILE = 'pad-1k.json'
FAMILY_FILE = 'family.json'
LEXICON_FILE = 'robomme-lexicon.json'
EAGLE_TOKENIZER_FILE = 'eagle-tokenizer.json'


class W7LError(ValueError):
    pass


def sha256_file(path) -> str:
    return cs.sha256_file(path)


def module_sha256() -> str:
    return sha256_file(__file__)


def code_sha256() -> dict:
    return {'w7l_text.py': module_sha256(), 'caption_slots.py': cs.module_sha256(), 's2_padding.py': s2.module_sha256()}


def table_files(family: str) -> dict:
    """(length, kind) -> table file name of one model family (caption-gen tables/<env>-<len>[-rule]-<family>.json)."""
    if family not in FAMILIES:
        raise W7LError('unknown model family %r' % family)
    return {(length, kind): '%s-%s%s-%s.json' % (ENV, length, '-rule' if kind == 'rule' else '', family)
            for length in cs.LENGTHS for kind in ('llm', 'rule')}


# ------------------------------------------------------------------------------------------------------ counters
class PaliFragments:
    """PaliGemma (pi0.5) tokens of a text fragment as the caption tables count them (caption_slots.PaliCounter: pieces
    of the cleaned text, no BOS) and of a whole prompt as the pi0.5 W1 model sees it (w1_data.token_count: BOS + cleaned
    text + the '\\n' token)."""

    family = 'paligemma'

    def __init__(self, sp):
        self.sp = sp
        self._frag, self._whole = {}, {}
        self._nl = len(sp.encode('\n'))

    @classmethod
    def from_model(cls, path):
        import sentencepiece
        return cls(sentencepiece.SentencePieceProcessor(model_file=str(path)))

    def __call__(self, text: str) -> int:
        n = self._frag.get(text)
        if n is None:
            n = len(self.sp.encode(text.strip().replace('_', ' ').replace('\n', ' ')))
            if len(self._frag) < 1_000_000:
                self._frag[text] = n
        return n

    def whole(self, text: str) -> int:
        n = self._whole.get(text)
        if n is None:
            n = len(self.sp.encode(text.strip().replace('_', ' ').replace('\n', ' '), add_bos=True)) + self._nl
            if len(self._whole) < 1_000_000:
                self._whole[text] = n
        return n


class EagleFragments:
    """Eagle (GR00T N1.6) text tokens without special tokens (caption_slots.HFCounter = GrootModel.text_tokens). Backed by
    a `tokenizers` Tokenizer (eval runners: tokenizer.json saved from the GR00T processor's fast tokenizer) or a
    transformers tokenizer (release builder)."""

    family = 'eagle'

    def __init__(self, encode):
        self._encode = encode
        self._frag = {}

    @classmethod
    def from_tokenizer_json(cls, path):
        from tokenizers import Tokenizer
        tok = Tokenizer.from_file(str(path))
        return cls(lambda text: len(tok.encode(text, add_special_tokens=False).ids))

    @classmethod
    def from_pretrained(cls, path):
        import os
        for k in ('HF_HUB_OFFLINE', 'TRANSFORMERS_OFFLINE'):
            os.environ.setdefault(k, '1')
        from transformers import AutoTokenizer
        tok = AutoTokenizer.from_pretrained(str(path))
        return cls(lambda text: len(tok(text, add_special_tokens=False)['input_ids']))

    def __call__(self, text: str) -> int:
        n = self._frag.get(text)
        if n is None:
            n = self._encode(text)
            if len(self._frag) < 1_000_000:
                self._frag[text] = n
        return n

    whole = __call__   # GR00T counts text tokens only (no BOS / newline token)


# -------------------------------------------------------------------------------------------------------- tables
class DenseTables:
    """The caption-gen lookup tables of one model family (LLM and rule tables for x2 and x4) and the entity lexicon of the
    decode check, read from a directory holding the files of table_files(family) and LEXICON_FILE."""

    def __init__(self, directory, family):
        self.dir = Path(directory)
        self.family = family
        self.files = {k: self.dir / name for k, name in table_files(family).items()}
        self.tables = {k: cs.load_json(p) for k, p in self.files.items()}
        for (length, kind), t in self.tables.items():
            if t.get('length') != length or t.get('source') != kind or t.get('env') != ENV:
                raise W7LError('%s is not the %s %s %s table' % (self.files[(length, kind)], ENV, length, kind))
            if t.get('select_for') not in (family, None):
                raise W7LError('%s was selected for %s, not %s' % (self.files[(length, kind)], t.get('select_for'), family))
        lex = cs.load_json(self.dir / LEXICON_FILE)
        self.lexicon = set(lex['lexicon'])
        self._decode = {}

    def table(self, length, kind):
        return self.tables[(length, kind)]

    def sha256(self) -> dict:
        out = {name.name: sha256_file(name) for name in self.files.values()}
        out[LEXICON_FILE] = sha256_file(self.dir / LEXICON_FILE)
        return out

    def decode(self, text):
        d = self._decode.get(text)
        if d is None:
            d = cs.decode_facts(ENV, text, self.lexicon)
            if len(self._decode) < 1_000_000:
                self._decode[text] = d
        return d

    def decode_problem(self, fields: dict):
        for f, (o, n) in fields.items():
            diff = cs.compare_facts(ENV, f, self.decode(o), self.decode(n))
            if diff:
                return '%s:%s' % (f, diff[0].split(':')[0])
        return None


def _variants(kind):
    return [('%s.%s' % (LLM_MODEL, s)) if kind == 'llm' else ('rule.%s' % s) for s in STYLES]


def _generic_rule_fields(prompt, length, tables, count):
    """Last resort for a prompt with a unit whose template is in no table: every unit keeps its table rewrite when the
    rule.s0 table has one, else gets the rule.s0 frame plan whose added tokens are nearest (ratio - 1) x its tokens."""
    rule = tables.table(length, 'rule')
    plans = (rule.get('rule_plans') or {}).get('rule.s0') or []
    ratio = cs.RATIOS[length]
    instr, fu = cs.prompt_units(ENV, BASE_PM, prompt)
    out = {}
    for f, units in fu:
        texts = []
        for u in units:
            t = cs.unit_rewrite(ENV, u, rule, 'rule.s0')
            if t is None:
                if not plans:
                    raise W7LError('rule table has no rule.s0 plans')
                want = (ratio - 1.0) * count(u.text)
                added = [count(cs.rule_text('x', 'rule.s0', pl)) - count('x') for pl in plans]
                j = min(range(len(plans)), key=lambda k: (abs(added[k] - want), k))
                t = cs.rule_text(u.text, 'rule.s0', plans[j])
            texts.append(t)
        out[f] = (cs.join_units(ENV, f, [u.text for u in units]), cs.join_units(ENV, f, texts, length))
    return instr, out


def dense_prompt(prompt: str, length: str, tables: DenseTables, count) -> tuple:
    """(dense text, source variant, attempts) of an I+PM prompt; see the module docstring for the rule. `count` is the
    family's fragment counter (PaliFragments / EagleFragments)."""
    ratio = cs.RATIOS[length]
    attempts = []
    for kind in ('llm', 'rule'):
        table = tables.table(length, kind)
        for variant in _variants(kind):
            try:
                instr, fields = cs.expand_fields(ENV, BASE_PM, prompt, table, variant)
            except cs.ParseError:
                attempts.append(variant + ':no-candidate')
                continue
            bad = tables.decode_problem(fields)
            if bad:
                attempts.append(variant + ':decode:' + bad)
                continue
            so = sum(count(o) for o, _ in fields.values())
            sn = sum(count(n) for _, n in fields.values())
            if not cs.within(sn, ratio * so):
                attempts.append('%s:length:%d/%d' % (variant, sn, so))
                continue
            return cs.render_prompt(ENV, BASE_PM, instr, {f: n for f, (_, n) in fields.items()}), variant, attempts
    try:
        instr, fields = cs.expand_fields(ENV, BASE_PM, prompt, tables.table(length, 'rule'), 'rule.s0')
        source = 'rule.s0!'
    except cs.ParseError:
        instr, fields = _generic_rule_fields(prompt, length, tables, count)
        source = 'rule-generic'
    return cs.render_prompt(ENV, BASE_PM, instr, {f: n for f, (_, n) in fields.items()}), source, attempts


def dense_ratio(prompt: str, text: str, count) -> float:
    """Tokens of the rewritten field values / tokens of the original field values (instruction and labels excluded)."""
    _, a = cs.parse_prompt(ENV, BASE_PM, prompt)
    _, b = cs.parse_prompt(ENV, BASE_PM, text)
    return sum(count(v) for v in b.values()) / max(1, sum(count(v) for v in a.values()))


# ------------------------------------------------------------------------------------------------------- padding
def pad_spec(typ: str, amount: int) -> dict:
    if typ not in PAD_TYPES:
        raise W7LError('unknown padding type %r' % typ)
    return {'version': s2.VERSION, 'setting': 'w7l-%s-a%d' % (typ, int(amount)), 'type': typ, 'amount': int(amount),
            'salt': s2.SALT}


def fit_pad_block(typ: str, amount: int, probe_prompt: str, whole_count) -> tuple:
    """(block text, tokens it adds) of s2_padding.Padder for one amount, generator key PAD_KEY (episode-independent)."""
    padder = s2.Padder(pad_spec(typ, amount), whole_count)
    block, got, _ = padder.pad(probe_prompt, PAD_KEY[0], PAD_KEY[1], amount=int(amount), typ=typ)
    return block, int(got)


def padded_prompt(own: str, typ: str, block: str) -> str:
    """The own prompt continued by the block on its last (memory) line, exactly as the s2p server appended it."""
    if typ not in PAD_TYPES:
        raise W7LError('unknown padding type %r' % typ)
    return own + s2.LEADS[typ] + block if block else own


def pad_amounts(null_template: dict, target: int = TARGET_TOKENS) -> dict:
    return {task: int(target) - int(spec['target_tokens']) for task, spec in null_template.items()}


def load_pads(path) -> dict:
    """{type: {task: {'amount', 'tokens', 'text', 'sha256'}}} from a pad-1k.json, every text re-hashed."""
    doc = cs.load_json(path)
    if doc.get('version') != VERSION:
        raise W7LError('%s version %r != %r' % (path, doc.get('version'), VERSION))
    for typ, by_task in doc['blocks'].items():
        for task, b in by_task.items():
            if hashlib.sha256(b['text'].encode()).hexdigest() != b['sha256']:
                raise W7LError('%s %s/%s text does not match its sha256' % (path, typ, task))
    return doc['blocks']


# ------------------------------------------------------------------------------------------------- one interface
def transform(condition: str, base_prompt: str, *, task=None, tables=None, count=None, pads=None) -> tuple:
    """(text, source) of a W7L condition from its base prompt (the I+PM or N prompt of the same frame)."""
    spec = CONDITIONS.get(condition)
    if spec is None:
        raise W7LError('not a W7L condition: %r' % (condition,))
    if spec['kind'] == 'dense':
        if tables is None or count is None:
            raise W7LError('%s needs the family tables and its fragment counter' % condition)
        text, source, _ = dense_prompt(base_prompt, spec['length'], tables, count)
        return text, source
    if pads is None or task is None:
        raise W7LError('%s needs the padding blocks and the task' % condition)
    block = pads[spec['pad']][task]
    return padded_prompt(base_prompt, spec['pad'], block['text']), 'pad.%s' % spec['pad']


class Runtime:
    """What the eval runner needs, loaded once from a directory laid out as TABLES_DIR (family.json, the family's tables,
    the lexicon, pad-1k.json, and for the Eagle family eagle-tokenizer.json). `pali_sp`: the runner's PaliGemma
    sentencepiece processor (robomme_context.PaligemmaCounter.sp) for the PaliGemma family."""

    def __init__(self, directory, pali_sp=None):
        self.dir = Path(directory)
        fam = cs.load_json(self.dir / FAMILY_FILE)
        self.family = fam['family']
        self.tables = DenseTables(self.dir, self.family)
        if self.family == 'paligemma':
            if pali_sp is None:
                raise W7LError('the PaliGemma family needs the runner\'s sentencepiece processor (--tokenizer / --pylib)')
            self.count = PaliFragments(pali_sp)
        else:
            self.count = EagleFragments.from_tokenizer_json(self.dir / EAGLE_TOKENIZER_FILE)
        self.pads = load_pads(self.dir / PAD_FILE)
        self.last_source = None    # source of the last rendered prompt (the overlay runner records it per chunk)
        self.source_counts = {}
        self.info = {'version': VERSION, 'family': self.family, 'dir': str(self.dir), 'code_sha256': code_sha256(),
                     'tables_sha256': self.tables.sha256(), 'pad_sha256': sha256_file(self.dir / PAD_FILE)}

    def render(self, condition, base_prompt, task):
        text, source = transform(condition, base_prompt, task=task, tables=self.tables, count=self.count, pads=self.pads)
        self.last_source = source
        self.source_counts[source] = self.source_counts.get(source, 0) + 1
        return text

    def describe(self):
        return dict(self.info, source_counts=dict(self.source_counts))


if __name__ == '__main__':
    sys.exit('library module; see build_w7l_release.py')
