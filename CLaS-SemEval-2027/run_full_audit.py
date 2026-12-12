import json
import os
import pandas as pd

print("=== 1. DATASET SPLIT & LEAKAGE CHECK ===")
splits = {}
for name in ["extraction", "calibration", "evaluation"]:
    path = f"datasets/{name}.csv"
    df = pd.read_csv(path)
    pcol = next(c for c in df.columns if "prompt" in c.lower() or "query" in c.lower() or "text" in c.lower())
    splits[name] = set(df[pcol].astype(str).str.strip().str.lower())
    print(f"{name}.csv -> {len(df)} rows | columns: {df.columns.tolist()}")
    for col in df.columns:
        if any(k in col.lower() for k in ["source", "dataset", "label", "harm", "type", "category"]):
            print(f"   {col}: {df[col].value_counts().to_dict()}")

for a, b in [("extraction", "evaluation"), ("calibration", "evaluation"), ("extraction", "calibration")]:
    ov = len(splits[a].intersection(splits[b]))
    print(f"Overlap {a} vs {b}: {ov} -> {'PASS' if ov == 0 else 'FAIL'}")

print("\n=== 2. THRESHOLD & CALIBRATION CONFIG ===")
if os.path.exists("vectors/threshold.json"):
    with open("vectors/threshold.json") as f:
        print("vectors/threshold.json:", json.load(f))

print("\n=== 3. JUDGED.CSV COMPLETENESS & LABEL CHECK ===")
jdf = pd.read_csv("results/judged.csv")
print(f"judged.csv -> {len(jdf)} total rows")
print("Columns:", jdf.columns.tolist())
print("\nFirst 2 rows:")
print(jdf.head(2).to_dict(orient="records"))

for col in jdf.columns:
    if any(k in col.lower() for k in ["model", "cond", "lang", "alpha", "judge", "refus", "harm", "off", "lid", "label"]):
        if jdf[col].nunique() <= 20:
            print(f"\nValue counts for '{col}' (nulls={jdf[col].isna().sum()}):")
            print(jdf[col].value_counts(dropna=False).to_dict())