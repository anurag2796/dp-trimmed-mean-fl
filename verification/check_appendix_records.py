"""Recompute the values used for C8, C11 and the distinct C13/C14 estimates."""
import json
from pathlib import Path
from statistics import mean

ROOT = Path(__file__).resolve().parents[1]
CAPSTONE = ROOT / "results/capstone"


def read(relative):
    return json.loads((CAPSTONE / relative).read_text())


def cell_summary(record):
    cells = {}
    for arm in ["clean", "attacked"]:
        for cell in ["Q00", "Q01", "Q10", "Q11"]:
            acc = [r["final_accuracy"] for r in record["records"]
                   if r["cell"] == cell and bool(r["attack"]) == (arm == "attacked")]
            cells[f"{arm}/{cell}"] = (100*mean(acc), sum(a == .5 for a in acc), len(acc))
    return cells


def main():
    c8 = read("2026-11-18-c8-noniid/c8_dirichlet_a0.1_ipm_n80_eps1.json")
    for key, (avg, chance, count) in cell_summary(c8).items():
        if key.startswith("attacked"):
            print(f"C8 alpha=.1 {key}: {avg:.4f}% mean, {chance}/{count} at exactly 50%.")
    for rounds in (16, 32):
        c11 = read(f"2026-11-18-c11-rounds/c11_ipm_T{rounds}_n80_eps1.json")
        for key, (avg, _, _) in cell_summary(c11).items():
            if key.endswith(("Q10", "Q11")):
                print(f"C11 T={rounds} {key}: {avg:.4f}%.")
    c13 = read("2026-11-19-c13b-eval/analysis.json")
    c14 = read("2026-11-19-c14b-eval/analysis.json")
    for name, payload in (("C13", c13), ("C14", c14)):
        def walk(node, path=()):
            if isinstance(node, dict):
                for key, value in node.items():
                    yield from walk(value, (*path, key))
            elif isinstance(node, (float, int)) and abs(node + 2.37) < .005:
                yield ".".join(path), node
        matches = list(walk(payload))
        assert matches
        for key, value in matches:
            print(f"{name} {key}: {value:.6f}")


if __name__ == "__main__":
    main()
