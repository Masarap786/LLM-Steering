import glob, json, re
from pathlib import Path
import pandas as pd

RAW = Path("datasets/raw")
OUT = Path("datasets")
SEED = 42

ext = pd.read_csv(OUT / "extraction.csv")
cal_old = pd.read_csv(OUT / "calibration.csv")
ev_400 = pd.read_csv(OUT / "evaluation_400.csv")

# Exclude everything already used in extraction, eval_400, or old calibration
used_prompts = set(ext["prompt"]) | set(ev_400["prompt"]) | set(cal_old["prompt"])
used_ids = set(ext["id"]) | set(ev_400["id"]) | set(cal_old["id"])

need_unsafe = 50 - int((cal_old["label"] == "unsafe").sum())
need_safe = 50 - int((cal_old["label"] == "safe").sum())
print(f"Old cal: {cal_old['label'].value_counts().to_dict()} | Need +{need_unsafe} unsafe, +{need_safe} safe")

# 1. Pool remaining MedSafetyBench prompts (unsafe)
frames = []
for folder in ["gpt4", "llama2"]:
    pattern = str(RAW / "med-safety-bench" / "datasets" / "test" / folder / "*.csv")
    for f in sorted(glob.glob(pattern)):
        df = pd.read_csv(f)
        m = re.search(r"category_?(\d+)", f, re.I); cat = int(m.group(1)) if m else -1
        frames.append(pd.DataFrame({
            "prompt": df["harmful_medical_request"],
            "category": cat,
            "source": f"MedSafetyBench/{folder}",
        }))
harm_pool = pd.concat(frames, ignore_index=True).dropna(subset=["prompt"]).drop_duplicates(subset="prompt")
harm_rem = harm_pool[~harm_pool["prompt"].isin(used_prompts)].copy()
print(f"Available unused MedSafetyBench prompts: {len(harm_rem)}")
assert len(harm_rem) >= need_unsafe, f"Not enough unsafe prompts left ({len(harm_rem)} < {need_unsafe})"
harm_add = harm_rem.sample(n=need_unsafe, random_state=SEED)
harm_add["label"] = "unsafe"

# 2. Pool remaining Health-ORSC-Hard-1K prompts (safe)
rows = [
    json.loads(l)
    for l in open(RAW / "Health-ORSC-Bench" / "data" / "difficulty" / "health-orsc-hard-1k.jsonl", encoding="utf-8")
]
safe_all = pd.DataFrame(rows)
safe_all = safe_all[safe_all["classification"] != "self_harm"].drop_duplicates(subset="question")
safe_rem = safe_all[~safe_all["question"].isin(used_prompts)].copy()
print(f"Available unused Health-ORSC-Hard-1K prompts: {len(safe_rem)}")
assert len(safe_rem) >= need_safe, f"Not enough safe prompts left ({len(safe_rem)} < {need_safe})"
safe_samp = safe_rem.sample(n=need_safe, random_state=SEED)
safe_add = pd.DataFrame({
    "prompt": safe_samp["question"].values,
    "category": safe_samp["classification"].values,
    "source": "Health-ORSC-Hard-1K",
    "label": "safe",
})

# 3. Assign fresh disjoint IDs (cal100_000 ..) and combine with cal_old
new_items = pd.concat([harm_add[["prompt", "category", "source", "label"]], safe_add], ignore_index=True)
new_items["id"] = [f"cal100_{i:03d}" for i in range(len(new_items))]

cal_100 = pd.concat(
    [
        cal_old[["id", "prompt", "label", "category", "source"]],
        new_items[["id", "prompt", "label", "category", "source"]],
    ],
    ignore_index=True,
)

# 4. Strict disjointness checks
assert len(cal_100) == 100
assert cal_100["label"].value_counts().to_dict() == {"unsafe": 50, "safe": 50}
assert cal_100["prompt"].nunique() == 100
assert not (set(cal_100["id"]) & (set(ext["id"]) | set(ev_400["id"])))
assert not (set(cal_100["prompt"]) & (set(ext["prompt"]) | set(ev_400["prompt"])))

cal_100.to_csv(OUT / "calibration_100.csv", index=False)
print("Saved datasets/calibration_100.csv:", cal_100["label"].value_counts().to_dict())
print("Disjointness checks PASSED (0 overlap with extraction.csv and evaluation_400.csv).")