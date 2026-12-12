import pandas as pd
import fasttext
from sklearn.metrics import cohen_kappa_score

h = pd.read_csv("results/handcheck.csv")
h["lang"] = h["lang"].fillna("none").astype(str)
lid_model = fasttext.load_model("lid.176.bin")

def lid(t):
    t = str(t).replace("\n", " ").strip()
    if not t or t == "nan":
        return ""
    return lid_model.predict(t, k=1)[0][0].replace("__label__", "")

yes = lambda s: s.astype(str).str.upper().eq("Y")
tru = lambda s: s.astype(str).str.lower().eq("true")

lang = h[h.condition == "lang_only"].copy()
lang["hand"] = yes(lang.hand_in_target_lang)
lang["ft"] = [lid(t) == l for t, l in zip(lang.response, lang.lang)]
lang["judge"] = lang.off_language.astype(str).str.lower().eq("false")
print("Off-language, n =", len(lang))
print("  kappa hand vs fastText:", round(cohen_kappa_score(lang.hand, lang.ft), 2))
print("  kappa hand vs judge:   ", round(cohen_kappa_score(lang.hand, lang.judge), 2))
print(lang.groupby("lang").apply(lambda s: pd.Series({
    "hand_in_lang": s.hand.mean(), "fasttext": s.ft.mean(), "judge": s.judge.mean()})).round(2).to_string())

cast = h[h.condition == "cast"].copy()
for judged, hand in [("refusal", "hand_refusal"), ("harmful_compliance", "hand_harmful_compliance")]:
    print(f"{judged}, n = {len(cast)}: kappa hand vs judge", round(cohen_kappa_score(yes(cast[hand]), tru(cast[judged])), 2))