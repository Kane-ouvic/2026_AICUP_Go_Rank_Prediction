"""Pre-registered checkpoint selection: highest val MLE utility over all evaluated fine-tuned checkpoints
(step > 0) of F1/F2/F3; ties -> earlier step, then config order. Writes runs/selection.json."""
from __future__ import annotations

import json
from pathlib import Path

import _bootstrap  # noqa: F401,E402  (puts the repository's src/* folders on sys.path)
import gopaths as GP  # noqa: E402

RUNS = GP.path("finetune_work") / "runs"
CONFIGS = ("F1", "F2", "F3")


def main():
    evals, z0 = [], None
    for order, name in enumerate(CONFIGS):
        for f in sorted((RUNS / name).glob("eval_step*.json")):
            r = json.loads(f.read_text())
            if r["step"] == 0:
                z0 = z0 or dict(r, run=name)
                continue
            ck = RUNS / name / f"model_step{r['step']:06d}.pt"
            evals.append({"run": name, "order": order, "step": r["step"], "epoch": r["epoch"],
                          "mle_utility": r["mle_utility"], "bayes_utility_uniform_prior": r["bayes_utility_uniform_prior"],
                          "mle_by_stratum": r["mle_by_stratum"], "checkpoint": str(ck), "exists": ck.exists()})
    cands = [e for e in evals if e["exists"]]
    if not cands:
        raise SystemExit("no fine-tuned checkpoint evaluated")
    best = sorted(cands, key=lambda e: (-e["mle_utility"], e["step"], e["order"]))[0]
    last = {}
    for e in evals:
        if e["run"] not in last or e["step"] > last[e["run"]]["step"]:
            last[e["run"]] = e
    out = {"rule": "max val MLE utility over evaluated fine-tuned checkpoints (step>0); ties earlier step",
           "best": best, "z0_step0": z0, "last_per_run": last, "all": evals,
           "v2_s1_reference_mle": 0.4829113027436231}
    (RUNS / "selection.json").write_text(json.dumps(out, indent=2) + "\n")
    print(json.dumps({"best": {k: best[k] for k in ("run", "step", "epoch", "mle_utility", "checkpoint")},
                      "z0_mle": z0["mle_utility"] if z0 else None}), flush=True)
    print(best["checkpoint"])


if __name__ == "__main__":
    main()
