"""Collect eval_ep*.json from every run dir into one markdown table."""
import glob, json, os, sys

root = sys.argv[1] if len(sys.argv) > 1 else "runs"
rows = []
for d in sorted(glob.glob(os.path.join(root, "*"))):
    fs = sorted(glob.glob(os.path.join(d, "eval_ep*.json")), key=lambda f: int(f.split("ep")[-1].split(".")[0]))
    if not fs:
        continue
    r = json.load(open(fs[-1]))
    rows.append((os.path.basename(d), r))
sets = ["COD10K", "CAMO", "NC4K"]
print("| run | " + " | ".join(f"{s} Sm/Fw/Em/MAE" for s in sets) + " |")
print("|---|" + "---|" * len(sets))
for n, r in rows:
    cells = []
    for s in sets:
        m = r.get(s)
        cells.append("-" if not m else f"{m['Sm']:.3f}/{m['Fw']:.3f}/{m['Em']:.3f}/{m['MAE']:.3f}")
    print(f"| {n} | " + " | ".join(cells) + " |")
