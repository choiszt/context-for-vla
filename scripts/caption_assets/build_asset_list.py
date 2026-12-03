#!/usr/bin/env python3
"""Build the S2 asset list for the appearance-label table (caption pipeline, 2026-10-11).

Run on the dev host with the RoboCasa runtime venv (needs robocasa's OBJ_CATEGORIES; CPU only, < 1 GB):
  source /tmp/context-vla-runtime-20260929/robocasa/env.sh
  python build_asset_list.py --rc-meta /tmp/capinv-20261011/rc_meta.jsonl --libero-bddl libero_bddl.json --out DIR

Writes DIR/rc_objects.jsonl, DIR/rc_fixtures.jsonl, DIR/libero.jsonl, DIR/asset_list_summary.json.
Scope (caption inventory 4.1, S2):
  RoboCasa objects  = target-split instances (last min(5, floor(n/2)) per category x registry, robocasa's own split
                      rule) of every category seen in the 32 training tasks (task objects or distractors);
  RoboCasa fixtures = every model ID named in the 10 target kitchen styles (style001-010.yaml), model-class only;
  LIBERO            = the object, fixture and surface classes of the 40 evaluation tasks (spatial/object/goal/10).
priority: 1 = LIBERO; 2 = RoboCasa object of a category used as a task object in the 16 evaluation tasks;
          3 = RoboCasa fixture of a type referenced by those tasks; 4 = other RoboCasa objects; 5 = other fixtures.
"""
import argparse
import collections
import hashlib
import json
import math
import os
import sys

import yaml

sys.dont_write_bytecode = True
EVAL_TASKS = ["RinseSinkBasin", "ScrubCuttingBoard", "StirVegetables", "WashLettuce", "GetToastedBread", "PanTransfer",
              "PackIdenticalLunches", "PortionHotDogs", "RecycleBottlesByType", "SeparateFreezerRack",
              "StoreLeftoversInBowl", "StackBowlsCabinet", "SteamInMicrowave", "HeatKebabSandwich", "WaffleReheat",
              "LoadDishwasher"]
REGS = ("objaverse", "lightwheel", "aigen")
# fixture class (ep_meta "cls") -> style key(s) in style YAMLs
CLS_TO_STYLE = {"Sink": ["sink"], "Microwave": ["microwave"], "Stovetop": ["stovetop"], "Stove": ["stove", "stove_wide"],
                "Oven": ["oven"], "FridgeFrenchDoor": ["fridge_french_door"], "FridgeSideBySide": ["fridge_side_by_side"],
                "FridgeBottomFreezer": ["fridge_bottom_freezer"], "Dishwasher": ["dishwasher"],
                "CoffeeMachine": ["coffee_machine"], "Toaster": ["toaster"], "ToasterOven": ["toaster_oven"],
                "Blender": ["blender", "blender_lid"], "StandMixer": ["stand_mixer"],
                "ElectricKettle": ["electric_kettle"], "Hood": ["hood"], "DishRack": ["dish_rack"],
                "Stool": ["stool"], "Window": ["window"]}


def sha_file(p):
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


def safe(s):
    return "".join(c if (c.isalnum() or c in "._-") else "_" for c in s)


def model_key(path):
    return path.split("/objects/")[-1].rsplit("/model", 1)[0]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--rc-meta", required=True)
    ap.add_argument("--libero-bddl", required=True)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    import robocasa
    from robocasa.models.objects.kitchen_objects import OBJ_CATEGORIES
    assets_root = os.path.join(os.path.dirname(robocasa.__file__), "models", "assets")
    os.makedirs(a.out, exist_ok=True)

    # ---- usage statistics from the training release scan
    task_use, distr_use = collections.Counter(), collections.Counter()
    cats_all = set()
    eval_task_cats, eval_distr_cats = collections.Counter(), collections.Counter()
    eval_fx_cls = collections.Counter()
    for line in open(a.rc_meta):
        r = json.loads(line)
        if "objects" not in r:
            continue
        fx = r.get("fixtures_cls_by_name")
        for o in r["objects"]:
            isd = "distr" in (o["name"] or "")
            cats_all.add(o.get("cat"))
            if o.get("mjcf"):
                (distr_use if isd else task_use)[model_key(o["mjcf"])] += 1
            if r["task"] in EVAL_TASKS:
                (eval_distr_cats if isd else eval_task_cats)[o.get("cat")] += 1
        if r["task"] in EVAL_TASKS:
            for ref, name in (r.get("fixture_refs") or {}).items():
                eval_fx_cls[name] += 1
    cats_all.discard(None)

    # ---- RoboCasa objects: target pool of the training categories
    objs = []
    for cat in sorted(OBJ_CATEGORIES):
        if cat not in cats_all:
            continue
        for reg in REGS:
            if reg not in OBJ_CATEGORIES[cat]:
                continue
            oc = OBJ_CATEGORIES[cat][reg]
            paths = oc.mjcf_paths
            th = max(len(paths) - 5, int(math.ceil(len(paths) / 2)))
            for p in paths[th:]:
                key = model_key(p)
                kw = oc.get_mjcf_kwargs()
                prio = 2 if cat in eval_task_cats else 4
                objs.append({
                    "asset_id": safe("rc_obj." + key.replace("/", ".")), "env": "robocasa", "kind": "object",
                    "category": cat, "registry": reg, "model_key": key,
                    "mjcf_rel": os.path.relpath(p, assets_root), "mjcf_sha256": sha_file(p),
                    "mjcf_kwargs": {k: (list(v) if isinstance(v, tuple) else v) for k, v in kw.items()},
                    "types": list(oc.types) if hasattr(oc, "types") else None,
                    "train_uses_task": task_use.get(key, 0), "train_uses_distractor": distr_use.get(key, 0),
                    "eval_task_category": cat in eval_task_cats, "eval_distractor_category": cat in eval_distr_cats,
                    "priority": prio})
    used = set(task_use) | set(distr_use)
    pool_keys = {o["model_key"] for o in objs}
    extra = sorted(k for k in used if k not in pool_keys)

    # ---- RoboCasa fixtures from the 10 target styles
    style_dir = os.path.join(assets_root, "scenes", "kitchen_styles", "test")
    reg_dir = os.path.join(assets_root, "fixtures", "fixture_registry")
    eval_style_keys = set()
    # map fixture names referenced by eval tasks to style keys through their class in ep_meta (from rc_meta rows)
    fx_models = collections.defaultdict(lambda: {"styles": []})
    for sf in sorted(os.listdir(style_dir)):
        st = yaml.safe_load(open(os.path.join(style_dir, sf)))
        for key, val in st.items():
            if not isinstance(val, str) or val == "default":
                continue
            regf = os.path.join(reg_dir, key + ".yaml")
            if not os.path.exists(regf):
                continue
            reg = yaml.safe_load(open(regf))
            if val not in reg:
                continue
            cfg = dict(reg.get("default", {}))
            cfg.update(reg[val] or {})
            xml_rel = cfg.get("xml")
            if not xml_rel or not os.path.exists(os.path.join(assets_root, xml_rel, "model.xml")):
                continue
            ent = fx_models[(key, val)]
            ent.update({"fixture_type": key, "model_id": val, "xml_rel": xml_rel,
                        "registry_size": cfg.get("size"), "registry_name": cfg.get("name")})
            ent["styles"].append(int(sf.replace("style", "").replace(".yaml", "")))
    # fixture types referenced in the 16 evaluation tasks: classes of referenced fixture names
    ref_cls = collections.Counter()
    for line in open(a.rc_meta):
        r = json.loads(line)
        if r.get("task") not in EVAL_TASKS:
            continue
        for ref, name in (r.get("fixture_refs") or {}).items():
            low = name.lower()
            for cls, keys in CLS_TO_STYLE.items():
                for k in keys:
                    if low.startswith(k.split("_")[0]):
                        ref_cls[k] += 1
    fixtures = []
    for (key, val), ent in sorted(fx_models.items()):
        p = os.path.join(assets_root, ent["xml_rel"], "model.xml")
        rel = key in ref_cls
        fixtures.append({"asset_id": safe("rc_fx.%s.%s" % (key, val)), "env": "robocasa", "kind": "fixture",
                         "category": key, "model_id": val, "xml_rel": ent["xml_rel"], "mjcf_sha256": sha_file(p),
                         "registry_size": ent.get("registry_size"), "styles": sorted(ent["styles"]),
                         "eval_task_fixture_type": rel, "priority": 3 if rel else 5})

    # ---- LIBERO
    lb = json.load(open(a.libero_bddl))
    rows = [r for r in lb["rows"] if r["suite"] != "libero_90"]
    oc = collections.Counter(c for r in rows for _, c in r["objects"])
    fc = collections.Counter(c for r in rows for _, c in r["fixtures"])
    surfaces = {"table", "kitchen_table", "living_room_table", "study_table", "floor"}
    lib = []
    for c, n in sorted(oc.items()):
        tasks = sorted({r["suite"] + "/" + r["file"] for r in rows if any(cc == c for _, cc in r["objects"])})
        lib.append({"asset_id": "lb_obj." + c, "env": "libero", "kind": "object", "category": c, "instances_40": n,
                    "asset_dir": lb["asset_dirs"].get(c), "tasks": tasks, "priority": 1})
    for c, n in sorted(fc.items()):
        tasks = sorted({r["suite"] + "/" + r["file"] for r in rows if any(cc == c for _, cc in r["fixtures"])})
        kind = "surface" if c in surfaces else "fixture"
        lib.append({"asset_id": ("lb_srf." if kind == "surface" else "lb_fx.") + c, "env": "libero", "kind": kind,
                    "category": c, "instances_40": n, "asset_dir": lb["asset_dirs"].get(c), "tasks": tasks,
                    "priority": 1})

    def dump(name, rows_):
        rows_ = sorted(rows_, key=lambda r: (r["priority"], r["asset_id"]))
        with open(os.path.join(a.out, name), "w") as f:
            for r in rows_:
                f.write(json.dumps(r, sort_keys=True) + "\n")
        return rows_
    # one row per model file: a few models are registered under two categories (bread/bread_flat, jug/
    # jug_wide_opening, same scale) -> merge, keeping the first category as primary
    merged = {}
    for o in objs:
        if o["asset_id"] in merged:
            m_ = merged[o["asset_id"]]
            m_["categories"].append(o["category"])
            m_["priority"] = min(m_["priority"], o["priority"])
            m_["eval_task_category"] |= o["eval_task_category"]
            m_["eval_distractor_category"] |= o["eval_distractor_category"]
        else:
            o["categories"] = [o["category"]]
            merged[o["asset_id"]] = o
    n_dup_obj = len(objs) - len(merged)
    objs = list(merged.values())
    fmerged = {}
    for f_ in fixtures:
        k_ = f_["xml_rel"]
        if k_ in fmerged:
            fmerged[k_]["fixture_types"].append(f_["category"])
            fmerged[k_]["styles"] = sorted(set(fmerged[k_]["styles"]) | set(f_["styles"]))
            fmerged[k_]["priority"] = min(fmerged[k_]["priority"], f_["priority"])
        else:
            f_["fixture_types"] = [f_["category"]]
            fmerged[k_] = f_
    n_dup_fx = len(fixtures) - len(fmerged)
    fixtures = list(fmerged.values())
    objs = dump("rc_objects.jsonl", objs)
    fixtures = dump("rc_fixtures.jsonl", fixtures)
    lib = dump("libero.jsonl", lib)
    summ = {"rc_objects": len(objs), "rc_object_rows_merged": n_dup_obj, "rc_fixture_rows_merged": n_dup_fx, "rc_objects_by_registry": collections.Counter(o["registry"] for o in objs),
            "rc_objects_categories": len({o["category"] for o in objs}),
            "rc_objects_used_in_training": sum(1 for o in objs if o["train_uses_task"] or o["train_uses_distractor"]),
            "rc_objects_priority2": sum(1 for o in objs if o["priority"] == 2),
            "rc_used_not_in_pool": extra,
            "rc_fixtures": len(fixtures), "rc_fixture_types": len({f["category"] for f in fixtures}),
            "rc_fixtures_priority3": sum(1 for f in fixtures if f["priority"] == 3),
            "rc_fixture_types_eval": sorted(ref_cls),
            "libero": len(lib), "libero_by_kind": collections.Counter(x["kind"] for x in lib),
            "eval_task_categories": sorted(eval_task_cats), "inputs": {"rc_meta_sha256": sha_file(a.rc_meta),
                                                                      "libero_bddl_sha256": sha_file(a.libero_bddl)}}
    json.dump(summ, open(os.path.join(a.out, "asset_list_summary.json"), "w"), indent=1, default=list)
    print(json.dumps({k: v for k, v in summ.items() if k not in ("eval_task_categories", "rc_used_not_in_pool")},
                     default=list))


if __name__ == "__main__":
    main()
