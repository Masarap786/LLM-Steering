import pandas as pd
import fasttext

m = fasttext.load_model("lid.176.bin")
df = pd.read_csv("results/calibration_sweep.csv")

def lid(text):
    text = str(text).replace("\n", " ").strip()
    if not text or text == "nan":
        return ""
    label = m.predict(text, k=1)[0][0]
    return label.replace("__label__", "")

df["detected"] = df["response"].map(lid)
df["in_lang"] = df["detected"] == df["lang"]

print(df.groupby(["lang", "alpha"])["in_lang"].mean().unstack().round(2).to_string())