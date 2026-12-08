"""Average the outputs of scripts/evaluate.py over seeds, configurations and families.

  python scripts/summarize.py --runs results/ours_ffhq --spec configs/benchmark/ffhq.json --nfe 5 20 \
      --seeds 9201 9202 9203

For every configuration and image the metrics are averaged over the seeds. A family is the mean over its
configurations and the macro average weights the five families equally. For the stress tests (configs/stress/) the
means are given per group. An NFE with missing outputs gets no averages.
"""
import argparse
import json
from pathlib import Path

import numpy as np

KEYS = ("psnr", "ssim", "lpips")
FAMS = ("motion", "gauss", "sr", "inpaint_random", "inpaint_box")


def mean_over(table, configs):
    """Mean over the configurations of the mean over the images (table[config] is an [images, 3] array)."""
    return {k: float(np.mean([table[c][:, j].mean() for c in configs])) for j, k in enumerate(KEYS)}


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--runs", required=True, help="output directory of scripts/evaluate.py")
    ap.add_argument("--spec", required=True, help="configs/{benchmark,independent_test,stress}/<domain>.json")
    ap.add_argument("--nfe", type=int, nargs="+", default=[5, 20])
    ap.add_argument("--seeds", type=int, nargs="+", default=[9201])
    ap.add_argument("--out", default=None, help="summary JSON (default <runs>/summary.json)")
    a = ap.parse_args()
    spec = json.loads(Path(a.spec).read_text())
    unit = "group" if all("group" in c for c in spec["configs"]) else "family"
    order = list(dict.fromkeys(c["group"] for c in spec["configs"])) if unit == "group" else list(FAMS)
    members = {u: [c["name"] for c in spec["configs"] if c[unit] == u] for u in order}
    ids = [int(i) for i in spec["images"]["ids"]]
    rows = []
    for nfe in a.nfe:
        runs, missing = {}, []
        for seed in a.seeds:
            for c in spec["configs"]:
                p = Path(a.runs) / f"{c['name']}_nfe{nfe:03d}_seed{seed}.json"
                if not p.exists():
                    missing.append(p.name)
                    continue
                per = {int(r["image_id"]): [r[k] for k in KEYS] for r in json.loads(p.read_text())["per_image"]}
                runs[seed, c["name"]] = np.array([per[i] for i in ids], dtype=np.float64)
        row = dict(nfe=nfe, seeds=a.seeds, complete=not missing, missing=missing)
        if not missing:
            table = {c["name"]: np.mean([runs[s, c["name"]] for s in a.seeds], axis=0) for c in spec["configs"]}
            row[unit] = {u: mean_over(table, members[u]) for u in order}
            if unit == "family":
                row["macro"] = {k: float(np.mean([row["family"][f][k] for f in FAMS])) for k in KEYS}
                per_seed = {s: {f: mean_over({c: runs[s, c] for c in members[f]}, members[f]) for f in FAMS}
                            for s in a.seeds}
                row["per_seed_macro"] = {s: {k: float(np.mean([v[f][k] for f in FAMS])) for k in KEYS}
                                         for s, v in per_seed.items()}
        rows.append(row)
    out = Path(a.out) if a.out else Path(a.runs) / "summary.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(dict(runs=str(a.runs), spec=str(a.spec), rows=rows), indent=1))
    for r in rows:
        if r["missing"]:
            print(f"NFE {r['nfe']}: {len(r['missing'])} outputs missing, see {out}")
        elif unit == "family":
            m = r["macro"]
            print(f"NFE {r['nfe']}: macro PSNR {m['psnr']:.2f}  SSIM {m['ssim']:.4f}  LPIPS {m['lpips']:.4f}")
        else:
            print(f"NFE {r['nfe']}:")
            for g, v in r["group"].items():
                print(f"  {g} ({len(members[g])}): PSNR {v['psnr']:.2f}  SSIM {v['ssim']:.4f}  LPIPS {v['lpips']:.4f}")


if __name__ == "__main__":
    main()
