"""Display the main comparison from the released results using standard Python."""
import argparse
import csv
from pathlib import Path

FAMILIES = ("π0.5", "GR00T N1.6", "Hy-VLA", "X-VLA", "OpenVLA-OFT", "NEO-VLA")
BENCHMARKS = {"LIBERO": FAMILIES, "RoboMME": FAMILIES,
              "RoboCasa365": ("π0.5", "GR00T N1.6", "Hy-VLA", "NEO-VLA")}
COLUMNS = ("Instruction only", "Appearance", "State, layout, robot",
           "Object properties", "Past actions", "Past observations",
           "Next step", "Remaining steps", "Motion direction", "Displacement")


def read_cells(records):
    """Check the published cell identities. Use the paper's paired gains."""
    cells = {}
    for row in records:
        if "gain by content sub-type" not in row["reported_in"].split("; "):
            continue
        key = (row["benchmark"], row["model_family"], row["context_kind"])
        if key in cells:
            raise ValueError(f"Duplicate main-table entry {key}")
        if (row["data_share_pct"], row["seed"], row["training_variant"]) != ("100", "0", "default recipe"):
            raise ValueError(f"Unexpected training condition for {key}")
        if key[2] == "Instruction only":
            value = float(row["success_rate_pct"])
            if not 0 <= value <= 100:
                raise ValueError(f"Invalid baseline for {key}")
        else:
            if row["gain_source"] != "paper":
                raise ValueError(f"Missing published gain for {key}")
            value = float(row["gain_vs_instruction_only_pts"])
            if not -100 <= value <= 100:
                raise ValueError(f"Invalid gain for {key}")
        cells[key] = value
    expected = {(b, f, k) for b, families in BENCHMARKS.items() for f in families for k in COLUMNS}
    if cells.keys() != expected:
        raise ValueError(f"Unexpected or missing entries {sorted(expected ^ cells.keys())}")
    return cells


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--benchmark", choices=BENCHMARKS, help="show just one benchmark")
    args = parser.parse_args()
    with Path(__file__).with_name("policies.csv").open(encoding="utf-8", newline="") as f:
        cells = read_cells(csv.DictReader(f))
    for benchmark, families in BENCHMARKS.items():
        if args.benchmark and args.benchmark != benchmark:
            continue
        print(f"\n{benchmark} | Instruction only (%) and changes in percentage points")
        print(f"{'Context':22}" + "".join(f"{name:>13}" for name in families))
        for i, kind in enumerate(COLUMNS):
            values = [cells[benchmark, family, kind] for family in families]
            print(f"{kind:22}" + "".join(f"{v:+13.1f}" if i and v else f"{v:13.1f}" for v in values))


if __name__ == "__main__":
    main()
