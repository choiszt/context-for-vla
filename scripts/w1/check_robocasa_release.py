"""Run the training job's own release checks (w1_checks.check_release) and norm-stat computation on a RoboCasa
release. Policy runtime (numpy 1.26, PyAV 17, sentencepiece 0.2.0):
  /tmp/context-vla-runtime-20260918/policy/bin/python scripts/w1/check_robocasa_release.py RELEASE_DIR [DATA_ROOT] [--no-files]
"""
import os as _cvla_os  # release mirror: internal paths come from the environment (see README)
CVLA_ROOT = _cvla_os.environ.get('CVLA_ROOT', '/path/to/context-for-vla')
import json
import sys
import time

ROOT = ("$CVLA_ROOT").replace("$CVLA_ROOT", CVLA_ROOT)
sys.path.insert(0, ROOT + "/scripts/w1")
import numpy as np  # noqa: E402
import sentencepiece  # noqa: E402
import w1_checks as wc  # noqa: E402
import w1_data as wd  # noqa: E402

args = [x for x in sys.argv[1:] if not x.startswith("--")]
release_dir = args[0]
check_files = "--no-files" not in sys.argv
sp = sentencepiece.SentencePieceProcessor(model_file=ROOT + "/cache/big_vision/paligemma_tokenizer.model")
manifest = json.load(open(release_dir + "/manifest.json"))
data_root = args[1] if len(args) > 1 else manifest["data_root"]
rel = wd.EnvRelease(release_dir, "robocasa", data_root)
out = {"release": release_dir, "data_root": data_root, "check_files": check_files}
for subset in wd.SUBSETS:
    t0 = time.time()
    res = wc.check_release(rel, subset, sp, check_files=check_files)
    res["seconds"] = round(time.time() - t0, 1)
    out["check_release_" + subset] = res
    t0 = time.time()
    stats, info = wd.compute_norm_stats(rel, subset)
    ref = json.load(open(release_dir + "/norm-zscore.json"))["subsets"][subset]
    out["norm_" + subset] = {
        "train_rows": info["train_rows"], "guarded_dims": info["guarded_dims"],
        "state_std_min": float(min(stats["state"]["std"])), "actions_std_min": float(min(stats["actions"]["std"])),
        # the training stats use 10-step action windows; the release reference is per frame
        "state_mean_max_abs_diff_vs_release_reference": float(np.max(np.abs(
            np.asarray(stats["state"]["mean"]) - np.asarray(ref["state"]["mean"])))),
        "seconds": round(time.time() - t0, 1)}
print("CHECK_RELEASE_OK " + json.dumps(out, default=str))
