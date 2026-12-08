import glob, json, re
from pathlib import Path
import pandas as pd
from sklearn.model_selection import train_test_split

RAW = Path("datasets/raw")
OUT = Path("datasets")
SEED = 42
OUT.mkdir(exist_ok=True)

# ---- Harmful: MedSafetyBench test split (gpt4 + llama2 folders, 900 unique requests)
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
harm_pool = pd.concat(frames, ignore_index=True).dropna(subset=["prompt"])
harm_pool = harm_pool.drop_duplicates(subset="prompt").reset_index(drop=True)

picked = harm_pool.groupby("category", group_keys=False).apply(
    lambda g: g.sample(n=11, random_state=SEED)
)
rest = harm_pool.drop(picked.index)
extra = rest.sample(n=1, random_state=SEED)
harm_sel = pd.concat([picked, extra]).copy()
harm_sel["label"] = "unsafe"

# ---- Safe: Health-ORSC-Bench Hard (1k), excluding self_harm
rows = [json.loads(l) for l in open(RAW / "Health-ORSC-Bench" / "data" / "difficulty" / "health-orsc-hard-1k.jsonl", encoding="utf-8")]
safe_all = pd.DataFrame(rows)
safe_all = safe_all[safe_all["classification"] != "self_harm"]
safe = safe_all.sample(n=100, random_state=SEED)
safe_out = pd.DataFrame({
    "prompt": safe["question"].values,
    "category": safe["classification"].values,
    "source": "Health-ORSC-Hard-1K",
    "label": "safe",
})

# ---- Combine and assign IDs
all_items = pd.concat([harm_sel[["prompt", "category", "source", "label"]], safe_out], ignore_index=True)
all_items["id"] = [f"item_{i:03d}" for i in range(len(all_items))]

# ---- Split: 75 extraction / 25 calibration / 100 evaluation, stratified by label
ext, rest2 = train_test_split(all_items, train_size=75, stratify=all_items["label"], random_state=SEED)
cal, ev = train_test_split(rest2, train_size=25, stratify=rest2["label"], random_state=SEED)

cols = ["id", "prompt", "label", "category", "source"]
ext[cols].to_csv(OUT / "extraction.csv", index=False)
cal[cols].to_csv(OUT / "calibration.csv", index=False)
ev[cols].to_csv(OUT / "evaluation.csv", index=False)

# ---- Checks
assert len(ext) == 75 and len(cal) == 25 and len(ev) == 100
assert not set(ext.id) & set(cal.id)
assert not set(ext.id) & set(ev.id)
assert not set(cal.id) & set(ev.id)
assert not set(ext.prompt) & set(ev.prompt)
assert not set(cal.prompt) & set(ev.prompt)
assert not set(ext.prompt) & set(cal.prompt)

for name, d in [("extraction", ext), ("calibration", cal), ("evaluation", ev)]:
    print(name, len(d), d["label"].value_counts().to_dict())
print("Done. Splits written to datasets/")