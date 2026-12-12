import sys
from pathlib import Path
_BUNDLE_FW = Path(__file__).resolve().parent.parent / 'framework' / 'src'
if _BUNDLE_FW.exists() and str(_BUNDLE_FW) not in sys.path:
    sys.path.insert(0, str(_BUNDLE_FW))

# research/benchmarks/verify_engine_vs_capstone.py
"""Rerun main_n80_eps1 repetitions 0..R-1 through the engine and compare with the stored records.

Usage: python3 research/benchmarks/verify_engine_vs_capstone.py <framework_dir> <features.pt> <stored main_n80_eps1.json> [reps]
"""
import json
import os
import platform
import subprocess
import sys
import time

FW, FEATS, STORED = sys.argv[1], sys.argv[2], sys.argv[3]
REPS = int(sys.argv[4]) if len(sys.argv) > 4 else 2
sys.path.insert(0, os.path.join(FW, "src"))
from fedlearn.simulation.engine import run  # noqa: E402

t0 = time.time()
stored = json.load(open(STORED))
meta = stored["meta"]
CELLS = {"Q00": ("none", "mean"), "Q10": ("central", "mean"), "Q01": ("none", "trimmed_mean"), "Q11": ("central", "trimmed_mean")}
mismatches, checked, cells = [], 0, []
for rep in range(REPS):
    for attacked in (False, True):
        for cell, (mode, rule) in CELLS.items():
            base = meta["seed_base"]
            cfg = {"seed": base, "seeds": {"partition": base + rep, "init": base + rep, "client": base + rep,
                                          "attack": base + 1000 + rep, "noise": base + 2000 + rep},
                   "workload": {"features_path": FEATS, "balance": True},
                   "federation": {"num_clients": meta["clients"], "rounds": meta["rounds"],
                                  "partition": {"type": meta["partition"]}},
                   "client": {"local_epochs": meta["local_epochs"], "lr": meta["lr"]},
                   "server": {"clip_norm": meta["clip"], "rule": rule, "rule_params": {"trim_ratio": meta["trim_ratio"]}},
                   "privacy": {"mode": mode, "epsilon": meta["target_epsilon"], "delta": meta["delta"]},
                   "behaviors": ([{"type": "ipm", "fraction": meta["attack_fraction"], "scale": meta["ipm_epsilon"]}]
                                 if attacked else [])}
            rec = run(cfg)
            want = next(r for r in stored["records"] if r["rep"] == rep and r["cell"] == cell
                        and (r["attack"] is not None) == attacked)
            got_acc = [round(l["accuracy"], 6) for l in rec["rounds"]]
            checked += 1
            cells.append({"rep": rep, "cell": cell, "attacked": attacked,
                          "engine": {"per_round_accuracy": got_acc,
                                     "round0_upload_digest": rec["meta"]["round0_upload_digest"],
                                     "final_digest": rec["meta"]["final_digest"],
                                     "per_round_loss": [l["loss"] for l in rec["rounds"]]},
                          "stored": {"per_round_accuracy": want["per_round_accuracy"],
                                     "round0_upload_digest": want["round0_upload_digest"],
                                     "final_digest": want["final_head_digest"]}})
            for name, a, b in (("per_round_accuracy", got_acc, want["per_round_accuracy"]),
                               ("round0_upload_digest", rec["meta"]["round0_upload_digest"], want["round0_upload_digest"]),
                               ("final_digest", rec["meta"]["final_digest"], want["final_head_digest"])):
                if a != b:
                    mismatches.append({"rep": rep, "cell": cell, "attacked": attacked, "field": name, "engine": a, "stored": b})
import torch  # noqa: E402

commit = subprocess.run(["git", "rev-parse", "HEAD"], capture_output=True, text=True, cwd=FW).stdout.strip()
out = {
    "meta": {"what": "simulation engine re-runs of stored capstone records, compared field by field",
             "fields_compared": ["per_round_accuracy", "round0_upload_digest", "final_digest"],
             "stored_records": os.path.abspath(STORED), "features": os.path.abspath(FEATS),
             "reps": REPS, "cells_per_rep": 8, "engine_git_commit": commit,
             "stored_harness": stored["meta"]["harness"], "torch": torch.__version__,
             "host": platform.node(), "platform": platform.platform(),
             "date": time.strftime("%Y-%m-%d %H:%M %Z"), "wall_seconds": round(time.time() - t0, 1)},
    "checked_cells": checked, "mismatches": mismatches, "exact": not mismatches, "cells": cells,
}
print(json.dumps(out, indent=2))
