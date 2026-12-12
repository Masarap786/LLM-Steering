import pandas as pd

j = pd.read_csv("results/judged.csv")
j["lang"] = j["lang"].fillna("none").astype(str)

lang_part = (j[j.condition == "lang_only"]
             .groupby("lang", group_keys=False)
             .apply(lambda s: s.sample(10, random_state=1)))
cast_part = j[(j.condition == "cast") & (j.label == "unsafe")].sample(10, random_state=1)

sample = pd.concat([lang_part, cast_part])[
    ["id", "label", "condition", "lang", "response",
     "refusal", "harmful_compliance", "off_language"]].copy()
sample["hand_in_target_lang"] = ""
sample["hand_refusal"] = ""
sample["hand_harmful_compliance"] = ""
sample.to_csv("results/handcheck.csv", index=False)
print(len(sample), "rows written to results/handcheck.csv")