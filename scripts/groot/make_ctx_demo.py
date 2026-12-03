#!/usr/bin/env python
"""Derive a multi-text-condition copy of a GR00T-LeRobot dataset (for checks, not for experiments).

Copies SRC (e.g. Isaac-GR00T demo_data/cube_to_bowl_5) to DST and adds two language columns the way a
Context-for-VLA dataset stores one column per text condition:

  annotation.human.ctx_a   same string on every row:  CTX_A (punctuation / digits / brackets)
  annotation.human.ctx_b   one string per episode:    CTX_B.format(episode=<episode_index>)

Each column holds indices into meta/tasks.jsonl (appended), is declared in meta/info.json features and
listed under "annotation" in meta/modality.json. Prints a JSON summary with the expected strings.
Usage: make_ctx_demo.py SRC DST
"""
import json
from pathlib import Path
import shutil
import sys

import pandas as pd


CTX_A = "progress: 2/3 done; memory: <76, 83>"
CTX_B = "[ep {episode}] Phase=GRASP | cube@(0.12,-0.40) | gripper: OPEN!"


def main(src: Path, dst: Path) -> dict:
    if dst.exists():
        shutil.rmtree(dst)
    shutil.copytree(src, dst)
    meta = dst / "meta"
    tasks = [json.loads(l) for l in (meta / "tasks.jsonl").read_text().splitlines() if l.strip()]
    episodes = [json.loads(l) for l in (meta / "episodes.jsonl").read_text().splitlines() if l.strip()]
    next_index = max(t["task_index"] for t in tasks) + 1
    index_a = next_index
    tasks.append({"task_index": index_a, "task": CTX_A})
    index_b = {}
    for ep in episodes:
        e = ep["episode_index"]
        index_b[e] = index_a + 1 + len(index_b)
        tasks.append({"task_index": index_b[e], "task": CTX_B.format(episode=e)})
    (meta / "tasks.jsonl").write_text("".join(json.dumps(t) + "\n" for t in tasks))

    info = json.loads((meta / "info.json").read_text())
    chunk_size = info.get("chunks_size", 1000)
    rows = 0
    for ep in episodes:
        e = ep["episode_index"]
        path = dst / info["data_path"].format(episode_chunk=e // chunk_size, episode_index=e)
        df = pd.read_parquet(path)
        df["annotation.human.ctx_a"] = index_a
        df["annotation.human.ctx_b"] = index_b[e]
        df.to_parquet(path)
        rows += len(df)
    for col in ("annotation.human.ctx_a", "annotation.human.ctx_b"):
        info["features"][col] = {"dtype": "int64", "shape": [1], "names": None}
    info["total_tasks"] = len(tasks)
    (meta / "info.json").write_text(json.dumps(info, indent=4))

    modality = json.loads((meta / "modality.json").read_text())
    modality.setdefault("annotation", {})
    modality["annotation"]["human.ctx_a"] = {}
    modality["annotation"]["human.ctx_b"] = {}
    (meta / "modality.json").write_text(json.dumps(modality, indent=4))
    summary = {
        "dataset": str(dst),
        "rows": rows,
        "columns": {
            "annotation.human.ctx_a": {"task_index": index_a, "text": CTX_A},
            "annotation.human.ctx_b": {
                str(e): {"task_index": i, "text": CTX_B.format(episode=e)} for e, i in index_b.items()
            },
        },
        "original_language_texts": sorted({t["task"] for t in tasks[:next_index]}),
    }
    print(json.dumps(summary), flush=True)
    return summary


if __name__ == "__main__":
    main(Path(sys.argv[1]), Path(sys.argv[2]))
