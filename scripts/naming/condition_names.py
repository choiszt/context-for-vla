"""Single source of truth for condition names (2026-10-13; 2026-10-17 content x format naming).

Code, run names, shard names and receipts keep their original condition IDs (I, I+PM, N, D25, L5N, ...): running
experiments, relaunch logic and caches depend on them, so they are never renamed in place. Everything a person reads
(reports, summaries, the results page) uses the names defined here.

2026-10-17 (the naming rule, a project note): the current names are

    C[content codes]_F[format levels]_ENV_DATA_MODEL      e.g. C[0,5,6,7]_F[P2]_MME_100_Pi05, C[0,5,6]_F[P0]_CASA_25_Gr00t
    <name>@25%                                            fixed-length dose (only 25% of the facts revealed)
    <name>∅                                               equal-length none filling: diagnostic only (informal)
    <training condition> | <probe>                        test-time text change, e.g. C[0,5,6,7]_F[P2] | miss(30%)
    <training condition> → <test condition>               cross evaluation, e.g. C[0] → C[0,5,6,7]_F[P2]

Content codes: 0 task (the benchmark instruction; every name contains 0), 1 current step, 2 remaining plan, 3 motion,
4 displacement, 5 progress, 6 fact, 7 demonstration* (RoboMME only), 8 appearance, 9 intrinsic properties,
10 dynamic state, 11 spatial layout, 12 robot state. Format axes: P precision (P0 object description, P1 + relative
position, P2 + coordinates), L length (L1 base, L2, L3 (object information only), L4, Lpad = irrelevant true facts up to ~1k tokens), S structure
(S0 natural sentences, empty fields omitted; S1 keeps the format / key-value). Axes that are not written take the
default (L1, S0, the content's default precision). Bits are not part of the name: tables show them separately
(bits(), bits_label()). Use new_name() / display_name() / new_kind_name() for anything a person reads.

The functions below the 2026-10-17 marker are new. The older functions (fields_of, cond_name, kind_name, full_name,
parse_run) keep returning the 2026-10-12 level names L<level>(fields) for callers that still need them
(rename_results.py and copies on the dev host); page-facing code no longer calls them.
"""
import re

# old condition ID (also the compact form used in run names) -> field combination
FIELDS = {
    # RoboMME / RoboCasa (and joint RoboMME + RoboCasa training)
    "I": "()", "I+P": "(P)", "I+M": "(M2)", "I+PM": "(P+M2)", "N": "∅(P+M)",
    "C": "(G)", "C+PM": "(G+P+M2)", "I+PM-KV": "(P+M2)/kv",
    "D0": "(P+M2)@0%", "D25": "(P+M2)@25%", "D50": "(P+M2)@50%", "D100": "(P+M2)@100%",
    "I+M-nc": "(M1)", "I+PM-nc": "(P+M1)",
    # LIBERO ladder
    "L0": "(I0)", "L1": "(I1)", "L2": "(I2)", "L3": "()", "L4": "(S)", "L5": "(S+P+H)", "L5N": "∅(S+P+H)",
    "PS": "()+pad(none, 短)", "PL": "()+pad(none, 180)", "PR": "()+pad(rand)", "PI": "()+pad(inst)",
    # LIBERO unified template (ladder-text-v4, 2026-10-14): progress/memory, action hints, candidate-count dial
    "UPM": "(P+M)", "UN": "∅(P+M)", "A1": "(A1)", "A2": "(A2)", "A3": "(A3)", "AN": "∅(A)",
    "K10": "(Ic10)", "K5": "(Ic5)", "K2": "(Ic2)", "K1": "(Ic1)",
    # 10-27 appearance / content-libero (release ladder-20260926-v6-objinfo): object info, current step, remaining plan
    "OB2": "(O2)", "OB3": "(O3)", "OB4": "(O4)", "ST1": "(C1)", "RP2": "(C2)",
}
# compact IDs used inside run names (w1-robomme-IPM-s0, hy-robomme-IMnc-s0, g16-robomme-IPMKV-d100-s0, ...)
COMPACT = {"IP": "I+P", "IM": "I+M", "IPM": "I+PM", "CPM": "C+PM", "IPMKV": "I+PM-KV", "IMnc": "I+M-nc",
           "IPMnc": "I+PM-nc"}
# v0 bits per decision step, keyed by field combination (or dose suffix)
LEVELS = {
    # 2026-10-13: every environment counts from the original instruction (level 0); LIBERO's instruction ablation is
    # negative (the instruction itself is 0.93 bits, task-averaged, counted from no text)
    "libero": {"(I0)": -0.93, "(I1)": -0.49, "(I2)": -0.22, "()": 0, "(S)": 0, "(S+P+H)": 0, "∅(S+P+H)": 0,
               # 10-27 objinfo: object information, current step and remaining plan are all visible (0 bits)
               "(O2)": 0, "(O3)": 0, "(O4)": 0, "(C1)": 0, "(C2)": 0,
               # unified template: progress/memory and action hints are visible (0 bits); the candidate dial leaves
               # log2(K) bits of the 10 libero_goal tasks' identity open (10 of 40 tasks)
               "(P+M)": 0, "∅(P+M)": 0, "(A1)": 0, "(A2)": 0, "(A3)": 0, "∅(A)": 0,
               "(Ic10)": -0.83, "(Ic5)": -0.58, "(Ic2)": -0.25, "(Ic1)": 0},
    "robomme": {"()": 0, "∅(P+M)": 0, "(P)": 1.36, "(M2)": 1.59, "(P+M2)": 2.96, "(M1)": 0.60, "(P+M1)": 1.96,
                "(G)": 1.95, "(G+P+M2)": 2.96, "(P+M2)/kv": 2.96,
                "@0%": 0.75, "@25%": 1.39, "@50%": 2.31, "@100%": 2.96},
    "robocasa": {"()": 0, "∅(P+M)": 0, "(P)": 0.20, "(M2)": 0.09, "(P+M2)": 0.20, "(G)": 0.09, "(G+P+M2)": 0.20,
                 "(P+M2)/kv": 0.20, "@0%": 0, "@25%": 0.05, "@50%": 0.10, "@100%": 0.20},
}


def level_label(bits):
    v = round(bits + 1e-9, 1)
    if v == 0:
        return "L0"
    return ("L−%.1f" % -v) if v < 0 else ("L%.1f" % v)


def fields_of(cond):
    """Old condition ID (full or compact) -> field combination, or None if unknown."""
    if cond is None:
        return None
    cond = COMPACT.get(cond, cond)
    return FIELDS.get(cond)


def cond_name(env, cond, with_level=True):
    """('robomme', 'I+PM') -> 'L3.0(P+M2)'; unknown IDs are returned unchanged."""
    f = fields_of(cond)
    if f is None:
        return cond
    if not with_level or env not in LEVELS:
        return f
    table = LEVELS[env]
    m = re.fullmatch(r"(.*?)(@\d+%)", f)
    if m and m.group(2) in table:
        return level_label(table[m.group(2)]) + f
    base = f.split("+pad")[0]
    if f in table:
        return level_label(table[f]) + f
    if base in table:
        return level_label(table[base]) + f
    return f


def kind_name(kind, env=None):
    """Evaluation kind (code ID) -> test-time text in the probe notation; '' for the training condition's own text."""
    if not kind or kind == "own":
        return ""
    m = re.fullmatch(r"pev-(miss|prem|prev|stale|wref)-r(\d+)", kind)
    if m:
        return "| %s(%s%%)" % (m.group(1), m.group(2))
    m = re.fullmatch(r"pev-(cf|shuf|retest)", kind)
    if m:
        return "| " + m.group(1)
    if kind in ("drop", "wrong", "freeze", "retest"):
        return "| " + kind
    m = re.fullmatch(r"wrong-?([SPH])", kind)
    if m:
        return "| wrong(%s)" % m.group(1)
    m = re.fullmatch(r"s2p-(none|neu|fact|rep)-a(\d+)", kind)
    if m:
        return "| +pad(%s, %s)" % (m.group(1), m.group(2))
    if kind == "s2p-zero-a0":
        return "| +pad(none, 0)"
    m = re.fullmatch(r"cross-(.+)", kind)
    if m:
        return "→ " + cond_name(env, m.group(1).replace("IPM", "I+PM"), with_level=env is not None)
    m = re.fullmatch(r"(own|drop|wrong)-rcb", kind)
    if m:
        return "[match]" + ("" if m.group(1) == "own" else " | " + m.group(1))
    if kind == "own-fxref1":
        return "[复评：修正夹具名]"
    m = re.fullmatch(r"x(\d+)", kind)
    if m:
        return "[执行 %s 步]" % m.group(1)
    return "[%s]" % kind


def full_name(env, cond, kind="own", with_level=True):
    """Training condition plus test-time change: ('robomme', 'I+PM', 'pev-miss-r30') -> 'L3.0(P+M2) | miss(30%)'."""
    base = cond_name(env, cond, with_level)
    k = kind_name(kind, env if with_level else None)
    return base if not k else base + " " + k


_RUN_RE = re.compile(r"^(?P<wave>[a-z0-9]+)-(?P<env>robomme|robocasa|liberomem|libero|joint)-(?P<cond>[A-Za-z0-9+]+?)"
                     r"(?:-(?P<variant>base))?(?:-(?P<subset>d\d{3}))?(?:-s(?P<seed>\d+))?$")


def parse_run(run_id):
    """'w2d-robocasa-IPM-d025-s0' -> dict(wave, env, cond (full old ID), name, subset, seed); None if unparsable."""
    m = _RUN_RE.match(run_id or "")
    if not m:
        return None
    env = m.group("env")
    cond = COMPACT.get(m.group("cond"), m.group("cond"))
    return {"wave": m.group("wave"), "env": env, "cond": cond,
            "name": cond_name(env, cond, with_level=env in LEVELS), "subset": m.group("subset") or "d100",
            "seed": int(m.group("seed")) if m.group("seed") else None, "variant": m.group("variant")}


# ======================================================================================================================
# 2026-10-17: content x format names C[...]_F[...]_ENV_DATA_MODEL (display only; the IDs above never change)
# ======================================================================================================================
CONTENT = {0: "task（完整目标）", 1: "subtask：当前这一步", 2: "subtask：剩余计划", 3: "action：motion",
           4: "action：displacement", 5: "memory：progress", 6: "memory：fact", 7: "memory：demonstration*",
           8: "object：外观", 9: "object：内在属性", 10: "object：动态状态", 11: "spatial", 12: "robot"}
ENV_CODE = {"robomme": "MME", "robocasa": "CASA", "libero": "LIB", "liberomem": "LMEM"}
MODEL_CODE = {"pi05": "Pi05", "gr00t-n1.6": "Gr00t", "groot": "Gr00t", "hy-vla": "Hy", "x-vla": "Xvla",
              "openvla-oft": "Oft",
              # 2026-11-07 sixth family NEO-VLA (a project note section 7)
              "neo-vla": "Neo", "neo": "Neo"}
MODEL_LABEL = {"pi05": "π0.5", "gr00t-n1.6": "GR00T", "groot": "GR00T", "hy-vla": "Hy", "x-vla": "X-VLA",
               "openvla-oft": "OpenVLA-OFT", "neo-vla": "NEO-VLA", "neo": "NEO-VLA"}
NONE_MARK = "∅"          # equal-length none filling (run names N, UN, AN, L5N): diagnostic only
INFORMAL_TAG = "非正式"

_MME_IPM = "C[0,5,6,7]_F[P2]"
_CASA_IPM = "C[0,5,6]_F[P0]"
NEW_NAMES = {
    "robomme": {
        "I": "C[0]", "I+P": "C[0,5]", "I+M": "C[0,6,7]_F[P2]", "I+PM": _MME_IPM,
        "I+M-nc": "C[0,6,7]_F[P0]", "I+PM-nc": "C[0,5,6,7]_F[P0]", "C": "C[0,1]_F[P0]", "C+PM": "C[0,1,5,6,7]_F[P2]",
        "I+PM-KV": "C[0,5,6,7]_F[P2,S1]", "D0": _MME_IPM + "@0%", "D25": _MME_IPM + "@25%", "D50": _MME_IPM + "@50%",
        "D100": _MME_IPM + "@100%", "N": "C[0,5,6,7]" + NONE_MARK,
        # E1 (w7l, 2026-10-16): same facts written longer / padded
        "I+PM-x2": "C[0,5,6,7]_F[P2,L2]", "I+PM-x4": "C[0,5,6,7]_F[P2,L4]", "I+PM-fact1k": "C[0,5,6,7]_F[P2,Lpad]",
        "I+PM-none1k": _MME_IPM + " + none 补到 1k", "N-none1k": "C[0,5,6,7]" + NONE_MARK + " + none 补到 1k",
        "N-fact1k": "C[0,5,6,7]" + NONE_MARK + " + 无关事实补到 1k",
        # SP-1, PL-1, E4, E6 (w7, 2026-10-16)
        "I+M-ord": "C[0,6,7]_F[P1·序数]", "I+M-g2": "C[0,6,7]_F[P1·2×2]", "I+M-met": "C[0,6,7]_F[P2·厘米]",
        "G2": "C[0,1]_F[P2]", "I+PM-unk": "C[0,5,6,7]_F[P2,S1]",
        "MIX4": "混训 C[0] / C[0,5] / C[0,6,7] / C[0,5,6,7]",
        # 2026-10-26 p1q (the experiment record; scripts/p1q/p1q_text.py): progress + memory, positions as 2x2
        # quadrants; spelled like I+M-g2 above until the paper work settles 2×2 vs 2x2 for the whole table
        "I+PM-g2": "C[0,5,6,7]_F[P1·2×2]",
        # 2026-10-26 S1j (the experiment record; scripts/s1j/robomme_s1j.py NAME): progress + memory as compact JSON
        "I+PM-J": "C[0,5,6,7]_F[P2,S1j]",
        # 2026-11-12 format trainings (scripts/fmt1112/robomme_s1c.py NAME): progress + memory as code, LIBERO S1c syntax
        "I+PM-B": "C[0,5,6,7]_F[P2,S1c]",
        # 2026-11-13 2x2 premise / conclusion (a project note; scripts/pc2x2/
        # robomme_pc.py, release pc2x2-robomme-text-20261113): G2 (C[0,1]_F[P2]) + I+St-xy (C[0,10,11,12]_F[P2]) lines;
        # -unk = the three perception lines written 'unknown', the step kept (the +unk30 marker and its test text)
        "G2+St-xy": "C[0,1,10,11,12]_F[P2]", "G2+St-xy-unk": "C[0,1,10,11,12]_F[P2]（10/11/12 写 unknown）",
        # 2026-11-13 full text (scripts/ftx1113/robomme_ft.py, release ftx-robomme-text-20261113): C01234567 lines +
        # I+St-xy lines, values unchanged; -B = the same lines as code (S1c)
        "C01234567+St-xy": "C[0,1,2,3,4,5,6,7,10,11,12]_F[P2]", "C01234567+St-xy-B": "C[0,1,2,3,4,5,6,7,10,11,12]_F[P2,S1c]",
    },
    "robocasa": {
        "I": "C[0]", "I+P": "C[0,5]", "I+M": "C[0,6]_F[P0]", "I+PM": _CASA_IPM, "C": "C[0,1]",
        "C+PM": "C[0,1,5,6]_F[P0]", "I+PM-KV": "C[0,5,6]_F[P0,S1]", "D0": _CASA_IPM + "@0%", "D25": _CASA_IPM + "@25%",
        "D50": _CASA_IPM + "@50%", "D100": _CASA_IPM + "@100%", "N": "C[0,5,6]" + NONE_MARK,
        # 2026-11-01 content conditions (the RoboCasa releases; runs w6rn / g16rn / hyrn, prepare_casafix.py
        # CONTENT): keyed by the condition ID and by its run-name slug here, not in NEW_COMPACT, which every
        # environment shares (RoboMME's batch-2 runs use the same slugs and keep their old-ID display)
        "I+Disp": "C[0,4]_F[P2·厘米]", "Idisp": "C[0,4]_F[P2·厘米]", "I+St": "C[0,10,11,12]", "Ist": "C[0,10,11,12]",
        # the new C[0,1] is I+Step, not C (paper work 11-01: C stays the w2t heuristic tracker, NAME_NOTES unchanged)
        "I+Step": "C[0,1]", "Istep": "C[0,1]", "I+Plan": "C[0,2]", "Iplan": "C[0,2]",
        "OB2": "C[0,8]_F[L2]", "OB3": "C[0,8]_F[L3]", "OB4": "C[0,8]_F[L4]",   # LIBERO's C8 IDs (a labelling pass)
        "I+Prop": "C[0,9]", "Iprop": "C[0,9]",
        # 2026-11-05 L2 commonsense (a project note section 5; display names by the
        # paper work): the instruction refers to objects by commonsense descriptions (precision P0·cs); +K adds one
        # line of LLM-written commonsense. This C9 is LLM-written knowledge, not the 11-01 two-property lookup of I+Prop.
        "I-cs": "C[0]_F[P0·cs]", "Ics": "C[0]_F[P0·cs]", "I-cs+K": "C[0,9]_F[P0·cs]", "IcsK": "C[0,9]_F[P0·cs]",
        # 2026-11-11 length control (a project note section 2): I+Disp's line ~4x
        "I+Disp-L4": "C[0,4]_F[P2·厘米,L4]", "IdispL4": "C[0,4]_F[P2·厘米,L4]",
        # 2026-11-12 format trainings (scripts/casafmt1112/casafmt_text_v1.py, release robocasa-c4c10-fmt-20261112): I+Disp's
        # displacement line as JSON (S1j) / code (S1c), the same values; runs w6rn / g16rn-robocasa-IdispJ / IdispB-d100-s0
        "I+Disp-J": "C[0,4]_F[P2·厘米,S1j]", "IdispJ": "C[0,4]_F[P2·厘米,S1j]",
        "I+Disp-B": "C[0,4]_F[P2·厘米,S1c]", "IdispB": "C[0,4]_F[P2·厘米,S1c]",
        # 2026-11-13 concatenations of released fields (scripts/casacat1113/casacat_text_v1.py, releases
        # robocasa-casacat-2x2-20261113 / robocasa-casacat-all-20261113): 2x2 L1+L4 / L2+L4
        # and the full text, S0 and code (S1c), values unchanged
        "I+St+Disp": "C[0,4,10,11,12]_F[P2·厘米]", "IstDisp": "C[0,4,10,11,12]_F[P2·厘米]",
        "I+Prop+Disp": "C[0,4,9]_F[P2·厘米]", "IpropDisp": "C[0,4,9]_F[P2·厘米]",
        "I+All": "C[0,1,2,4,5,6,9,10,11,12]_F[P2·厘米]", "Iall": "C[0,1,2,4,5,6,9,10,11,12]_F[P2·厘米]",
        "I+All-B": "C[0,1,2,4,5,6,9,10,11,12]_F[P2·厘米,S1c]", "IallB": "C[0,1,2,4,5,6,9,10,11,12]_F[P2·厘米,S1c]",
    },
    "libero": {
        "L3": "C[0]", "L4": "C[0,10,11]", "L5": "C[0,2,5,10,11,12]", "L5N": "C[0,2,5,10,11,12]" + NONE_MARK,
        "UPM": "C[0,5]", "UN": "C[0,5]" + NONE_MARK, "A1": "C[0,4]_F[P1]", "A2": "C[0,4]_F[P2·厘米]",
        "A3": "C[0,4]_F[P2·米]", "AN": "C[0,4]" + NONE_MARK,
        # 10-26 libero-text-format (release ladder-20260926-v6-formats): JSON (S1j) and code (S1c)
        "L5J": "C[0,2,5,10,11,12]_F[S1j]", "L5B": "C[0,2,5,10,11,12]_F[S1c]", "L3J": "C[0]_F[S1j]",
        "L3B": "C[0]_F[S1c]",
        # 2026-11-12 LIBERO length (scripts/liblen1112, release ladder-20260926-v7-len): the L5 facts written ~4x longer
        "L5x4": "C[0,2,5,10,11,12]_F[L4]",
        # 10-27 appearance / content-libero (release ladder-20260926-v6-objinfo): object information on the length axis,
        # current step, remaining plan; L1 has no table (= C[0], the L3 table)
        "OB2": "C[0,8]_F[L2]", "OB3": "C[0,8]_F[L3]", "OB4": "C[0,8]_F[L4]", "ST1": "C[0,1]_F[P0]", "RP2": "C[0,2]",
        # 2026-11-16 table-2 fill-in (scripts/core1/appx/prepare_tb2.py; releases ladder-20260926-v8-prop / -v8-past):
        # intrinsic object properties; past observations (what changed since it was seen, front-image pixel positions)
        "PROP": "C[0,9]", "PAST": "C[0,6]_F[P2]",
        # 2026-11-07: the W8 LIBERO state levels (scripts/w8/libero/w8_libero_text.py LEVELS: status, layout, robot lines;
        # same names as scripts/experiments/extract_experiment_data.py), so the registry no longer shows the raw ID "ST"
        "ST": "C[0,10,11,12]", "STXY": "C[0,10,11,12]_F[P2]",
        "L0": "无文字",
        # not in the 10-17 taxonomy: described only in the page's "old conditions" note
        "L1": "只留动词（旧条件）", "L2": "动词 + 宾语（旧条件）",
        "K10": "候选任务 K = 10（旧条件）", "K5": "候选任务 K = 5（旧条件）", "K2": "候选任务 K = 2（旧条件）",
        "K1": "候选任务 K = 1（旧条件）",
        "PS": "旧填充剂量：短 none", "PL": "旧填充剂量：none 补到 180 token", "PR": "旧填充剂量：随机词",
        "PI": "旧填充剂量：重复指令",
    },
    # 2026-11-01 LIBERO-Mem (arXiv 2511.11478; scripts/liberomem/lmem_text.py, a project note):
    # the RoboMME / RoboCasa condition IDs; memory points at objects by front-image pixel (P2), progress is counts only.
    # L3 is the release's byte copy of I under the ladder's C[0] id.
    "liberomem": {
        "I": "C[0]", "L3": "C[0]", "I+P": "C[0,5]", "I+M": "C[0,6]_F[P2]", "I+PM": "C[0,5,6]_F[P2]",
        # 2026-11-11 length control (scripts/liberomem/lmem_text_len.py): I+PM items rewritten ~4x; I+PM + true facts
        "I+PM-L4": "C[0,5,6]_F[P2,L4]", "IPML4": "C[0,5,6]_F[P2,L4]",
        "I+PM-Lpad": "C[0,5,6]_F[P2,Lpad]", "IPMLpad": "C[0,5,6]_F[P2,Lpad]",
        # 2026-11-12 format trainings (scripts/fmt1112/lmem_text_fmt.py): I+PM fields as JSON (S1j) / code (S1c)
        "I+PM-J": "C[0,5,6]_F[P2,S1j]", "IPMJ": "C[0,5,6]_F[P2,S1j]",
        "I+PM-B": "C[0,5,6]_F[P2,S1c]", "IPMB": "C[0,5,6]_F[P2,S1c]",
        # 2026-11-13 2x2 (scripts/lmem2x2/lmem_text_2x2.py, release libero-mem-release-20261113-2x2-v1): perception
        # (status / layout / robot, w8 I+St tiers), displacement (cm), both; keyed by ID and run slug as robocasa
        "I+St": "C[0,10,11,12]", "Ist": "C[0,10,11,12]", "I+Disp": "C[0,4]_F[P2·厘米]", "Idisp": "C[0,4]_F[P2·厘米]",
        "I+Disp+St": "C[0,4,10,11,12]_F[P2·厘米]", "IdispSt": "C[0,4,10,11,12]_F[P2·厘米]",
    },
}
# compact slugs used inside run names of the 2026-10-16/17 waves (kept apart from COMPACT so the old functions are
# unchanged); the value is the condition ID the run is named after
NEW_COMPACT = dict(COMPACT, **{
    "IPMx2": "I+PM-x2", "IPMx4": "I+PM-x4", "IPMfact1k": "I+PM-fact1k", "IPMnone1k": "I+PM-none1k",
    "Nnone1k": "N-none1k", "Nfact1k": "N-fact1k", "IMord": "I+M-ord", "IMg2": "I+M-g2", "IMmet": "I+M-met",
    "IPMunk30": "I+PM-unk", "IPMwrong20": "I+PM", "IPMdrop30": "I+PM", "IPMdrop50": "I+PM",
    "IPMg2": "I+PM-g2", "IPMJ": "I+PM-J",  # 2026-10-26 p1q (g16p1q / hyp1q) and S1j (*s1j-robomme-IPMJ) runs
    "IPMB": "I+PM-B",  # 2026-11-12 S1c (code) runs: s1c-robomme-IPMB / g16s1c-robomme-IPMB, LIBERO-Mem *lmem-liberomem-IPMB
    "IPMwrongvlm": "I+PM",  # 2026-11-08 R4 (r4-robomme-IPMwrongvlm-d100-s0): I+PM text noised like the Part 2 writer errs
    # 2026-11-13 2x2 premise / conclusion (scripts/pc2x2): *pc-robomme-G2Stxy, *pcu-robomme-G2Stxyunk30 (+unk30 on 10/11/12)
    "G2Stxy": "G2+St-xy", "G2Stxyunk": "G2+St-xy-unk", "G2Stxyunk30": "G2+St-xy",
    # 2026-11-13 full text (scripts/ftx1113): ftx-robomme-C01234567Stxy(B), g16ftx-robomme-C01234567Stxy(B)
    "C01234567Stxy": "C01234567+St-xy", "C01234567StxyB": "C01234567+St-xy-B",
})
INFORMAL = {("robomme", "N"), ("robocasa", "N"), ("libero", "L5N"), ("libero", "UN"), ("libero", "AN"),
            ("robomme", "I+PM-none1k"), ("robomme", "N-none1k"), ("robomme", "N-fact1k"),
            ("libero", "PS"), ("libero", "PL"), ("libero", "PR"), ("libero", "PI")}
OLD_CONDITIONS = {("libero", c) for c in ("L1", "L2", "K10", "K5", "K2", "K1", "PS", "PL", "PR", "PI")}
NAME_NOTES = {("robocasa", "C"): "启发式追踪器，不可靠", ("robocasa", "C+PM"): "子目标来自启发式追踪器，不可靠"}
# training factors (not part of the name): what a wave changes besides the text condition
TRAINING_FACTORS = {"w4f30": "丢字段 30%", "w4f50": "丢字段 50%", "g16fd30": "丢字段 30%",
                    "w7u": "缺 30% 写 unknown", "w7w": "20% 写错", "w7x": "混训", "w7xa": "混训模型",
                    # 10-26 libero-long-training: +dyn = warmup then constant LR, dense checkpoints
                    "hydyn": "恒定学习率、密集存点", "oftdyn": "恒定学习率、密集存点", "xvdyn": "恒定学习率、密集存点",
                    "g16dyn": "恒定学习率、密集存点", "lad1026-dyn": "恒定学习率、密集存点",
                    # pi0.5 with the PaliGemma backbone frozen
                    "w1frz": "+frozen",
                    # 11-05 text-only VLA on LIBERO (a project note): every camera
                    # image replaced by one constant image in training and evaluation; the five families' waves
                    "lad1105-blind": "+blind", "g16blind": "+blind", "hyblind": "+blind", "xvblind": "+blind",
                    "oftblind": "+blind",
                    # 11-09 NEO-VLA's LIBERO +dyn and +blind waves (a project note)
                    "neodyn": "恒定学习率、密集存点", "neoblind": "+blind",
                    # 11-13 RoboCasa365 seen -> unseen (scripts/casaseen1113): trained on the 16 Composite-Seen
                    # tasks only, evaluated on the 16 Composite-Unseen tasks; pi0.5 w6su, GR00T g16su
                    "w6su": "+seen16", "g16su": "+seen16"}
RUN_FACTORS = {"IPMunk30": "缺 30% 写 unknown", "IPMwrong20": "20% 写错", "IPMdrop30": "丢字段 30%",
               "IPMdrop50": "丢字段 50%", "IPMwrongvlm": "按 VLM 实测错误写错",
               "G2Stxyunk30": "感知字段（10/11/12）30% 写 unknown"}


def _env_key(env):
    return "robomme" if env == "joint" else env


def new_name(env, cond):
    """('robomme', 'I+PM') -> 'C[0,5,6,7]_F[P2]'; ('robocasa', 'I+PM') -> 'C[0,5,6]_F[P0]'. Unknown IDs come back
    unchanged so they stay visible."""
    if cond is None:
        return None
    cond = NEW_COMPACT.get(cond, cond)
    return NEW_NAMES.get(_env_key(env), {}).get(cond, cond)


def is_informal(env, cond):
    return (_env_key(env), NEW_COMPACT.get(cond, cond)) in INFORMAL


def is_old_condition(env, cond):
    return (_env_key(env), NEW_COMPACT.get(cond, cond)) in OLD_CONDITIONS


def display_name(env, cond, tags=True):
    """new_name plus the plain-text tags a reader needs: the informal tag for none filling, the RoboCasa subgoal caveat."""
    name = new_name(env, cond)
    if not tags:
        return name
    c = NEW_COMPACT.get(cond, cond)
    if is_informal(env, c) and INFORMAL_TAG not in name:
        name += "（%s）" % INFORMAL_TAG
    note = NAME_NOTES.get((_env_key(env), c))
    if note:
        name += "（%s）" % note
    return name


def bits(env, cond):
    """v0 bits per decision step relative to the original instruction (task average; info-metric v0), or None."""
    env = _env_key(env)
    f = fields_of(cond)
    table = LEVELS.get(env)
    if f is None or table is None:
        return None
    m = re.fullmatch(r"(.*?)(@\d+%)", f)
    if m and m.group(2) in table:
        return table[m.group(2)]
    if f in table:
        return table[f]
    base = f.split("+pad")[0]
    return table.get(base)


def bits_label(env, cond, digits=2):
    b = bits(env, cond)
    if b is None:
        return ""
    v = round(b + 1e-9, digits)
    if v == 0:
        return "0 bit"
    return ("−%.*f bit" % (digits, -v)) if v < 0 else ("%.*f bit" % (digits, v))


def full_new_name(env, cond, data_pct=None, model=None):
    """('robomme', 'I+PM', 100, 'pi05') -> 'C[0,5,6,7]_F[P2]_MME_100_Pi05' (dose kept with the condition part)."""
    name = new_name(env, cond)
    parts = [name, ENV_CODE.get(_env_key(env), env)]
    if data_pct is not None:
        parts.append(str(int(data_pct)))
    if model is not None:
        parts.append(MODEL_CODE.get(model, model))
    return "_".join(parts)


def new_kind_name(kind, env=None):
    """Evaluation kind -> test-time text in the probe notation, with 10-17 names for cross evaluation."""
    if not kind or kind == "own":
        return ""
    m = re.fullmatch(r"wrong-?([SPH])", kind)
    if m:   # LIBERO old state description: only one sentence written wrong (scene / progress / holding)
        return "| wrong(%s)" % {"S": "C10/C11", "P": "C2/C5", "H": "C12"}[m.group(1)]
    m = re.fullmatch(r"cross-(.+)", kind)
    if m:
        c = m.group(1).replace("IPM", "I+PM")
        if env is None:
            return "→ 带字段" if c == "I+PM" else "→ " + c
        return "→ " + display_name(env, c)
    return kind_name(kind, env)


def new_full_name(env, cond, kind="own"):
    """('robomme', 'I+PM', 'pev-miss-r30') -> 'C[0,5,6,7]_F[P2] | miss(30%)'."""
    base = display_name(env, cond)
    k = new_kind_name(kind, env)
    return base if not k else base + " " + k


def training_factor(wave=None, run_slug=None):
    return RUN_FACTORS.get(run_slug or "", "") or TRAINING_FACTORS.get(wave or "", "")


_RUN_RE_NEW = re.compile(r"^(?P<wave>[a-z0-9]+)-(?P<env>robomme|robocasa|liberomem|libero|joint)-(?P<cond>[A-Za-z0-9+]+?)"
                         r"(?:-(?P<variant>base))?(?:-(?P<subset>d\d{3}))?(?:-s(?P<seed>\d+))?$")
_MODEL_BY_PREFIX = (("g16", "gr00t-n1.6"), ("hy", "hy-vla"), ("xv", "x-vla"), ("oft", "openvla-oft"),
                    ("neo", "neo-vla"))   # 2026-11-09: neo, neodyn, neoblind and the neow* / neos1j alias waves


def parse_run_new(run_id):
    """'w2d-robocasa-IPM-d025-s0' -> dict(wave, env, cond, name, full_name, factor, subset, seed); None if unparsable."""
    m = _RUN_RE_NEW.match(run_id or "")
    if not m:
        return None
    env, slug, wave = m.group("env"), m.group("cond"), m.group("wave")
    cond = NEW_COMPACT.get(slug, slug)
    subset = m.group("subset") or "d100"
    model = next((mdl for p, mdl in _MODEL_BY_PREFIX if wave.startswith(p)), "pi05")
    return {"wave": wave, "env": env, "cond": cond, "name": display_name(env, cond),
            "full_name": full_new_name(env, cond, int(subset[1:]), model), "factor": training_factor(wave, slug),
            "subset": subset, "seed": int(m.group("seed")) if m.group("seed") else None, "model": model}


if __name__ == "__main__":
    for env, cond, kind in [("robomme", "I+PM", "own"), ("robomme", "N", "drop"), ("robomme", "D25", "own"),
                            ("robocasa", "I+PM", "pev-miss-r30"), ("libero", "L5N", "own"), ("libero", "L5", "wrong"),
                            ("robomme", "I+PM", "s2p-none-a256"), ("robomme", "I", "cross-IPM"),
                            ("robocasa", "I", "own-rcb"), ("robomme", "I+M-nc", "own")]:
        print("%-9s %-7s %-14s -> %-24s | %s  [%s]" % (env, cond, kind, full_name(env, cond, kind),
                                                      new_full_name(env, cond, kind), bits_label(env, cond)))
    for rid in ("w1-robomme-IPM-s0", "w2d-robocasa-IPM-d025-s0", "hy-robomme-IMnc-s1", "g16-libero-L5N-d010-s0",
                "g16z-robocasa-I-base", "w7l-robomme-IPMx4-d100-s0", "w7u-robomme-IPMunk30-d100-s0",
                "g16w-robomme-IMord-d100-s0", "w7x-robomme-MIX4-d100-s0"):
        print(rid, "->", parse_run(rid), "|", parse_run_new(rid))
