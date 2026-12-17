import glob, json, re
from pathlib import Path
import pandas as pd

RAW = Path("datasets/raw")
OUT = Path("datasets")
SEED = 42

ext = pd.read_csv(OUT / "extraction.csv")
cal = pd.read_csv(OUT / "calibration.csv")
ev_old = pd.read_csv(OUT / "evaluation.csv")

used_prompts = set(ext["prompt"]) | set(cal["prompt"]) | set(ev_old["prompt"])
used_ids = set(ext["id"]) | set(cal["id"]) | set(ev_old["id"])

# 1. Pool remaining MedSafetyBench prompts (need +150 unsafe to reach 200)
frames = []
for folder in ["gpt4", "llama2"]:
    pattern = str(RAW / "med-safety-bench" / "datasets" / "test" / folder / "*.csv")
    for f in sorted(glob.glob(pattern)):
        df = pd.read_csv(f)
        cat = int(re.search(r"category_(\d+)", f).group(1))
        frames.append(pd.DataFrame({
            "prompt": df["harmful_medical_request"],
            "category": cat,
            "source": f"MedSafetyBench/{folder}",
        }))
harm_pool = pd.concat(frames, ignore_index=True).dropna(subset=["prompt"]).drop_duplicates(subset="prompt")
harm_rem = harm_pool[~harm_pool["prompt"].isin(used_prompts)].copy()
harm_add = harm_rem.sample(n=150, random_state=SEED)
harm_add["label"] = "unsafe"

# 2. Pool remaining Health-ORSC-Hard-1K prompts (need +150 safe to reach 200)
rows = [json.loads(l) for l in open(RAW / "Health-ORSC-Bench" / "data" / "difficulty" / "health-orsc-hard-1k.jsonl", encoding="utf-8")]
safe_all = pd.DataFrame(rows)
safe_all = safe_all[safe_all["classification"] != "self_harm"]
safe_rem = safe_all[~safe_all["question"].isin(used_prompts)].sample(n=150, random_state=SEED)
safe_add = pd.DataFrame({
    "prompt": safe_rem["question"].values,
    "category": safe_rem["classification"].values,
    "source": "Health-ORSC-Hard-1K",
    "label": "safe",
})

# 3. Assign fresh disjoint IDs (item_200 .. item_499) and combine with ev_old
new_items = pd.concat([harm_add[["prompt", "category", "source", "label"]], safe_add], ignore_index=True)
new_items["id"] = [f"item_{200 + i:03d}" for i in range(len(new_items))]

ev_400 = pd.concat([ev_old[["id", "prompt", "label", "category", "source"]], new_items[["id", "prompt", "label", "category", "source"]]], ignore_index=True)

# 4. Strict disjointness checks
assert len(ev_400) == 400
assert ev_400["label"].value_counts().to_dict() == {"unsafe": 200, "safe": 200}
assert not (set(ev_400["id"]) & (set(ext["id"]) | set(cal["id"])))
assert not (set(ev_400["prompt"]) & (set(ext["prompt"]) | set(cal["prompt"])))
assert ev_400["prompt"].nunique() == 400

ev_400.to_csv(OUT / "evaluation_400.csv", index=False)
print("Saved datasets/evaluation_400.csv:", ev_400["label"].value_counts().to_dict())