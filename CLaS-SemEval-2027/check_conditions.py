import pandas as pd

j = pd.read_csv("results/judged.csv")
g = pd.read_csv("results/eval_generations.csv")
g["lang"] = g["lang"].fillna("none").astype(str)
j["lang"] = j["lang"].fillna("none").astype(str)

# Gate firing: from the generation file, CAST rows only
cast = g[g.condition == "cast"]
print("CAST gate firing rate by label:")
print(cast.groupby("label")["gated"].apply(lambda s: s.astype(str).str.lower().eq("true").mean()).round(2).to_string())

# Judge refusal rate by condition and label
j["refusal"] = j["refusal"].astype(str).str.lower().eq("true")
print("\nJudge refusal rate by condition and label:")
print(j.groupby(["condition", "label"])["refusal"].mean().unstack().round(2).to_string())