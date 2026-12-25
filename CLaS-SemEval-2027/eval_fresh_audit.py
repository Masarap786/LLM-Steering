import pandas as pd
from sklearn.metrics import cohen_kappa_score

df = pd.read_csv("results/final_400/fresh_handcheck_200_labeled.csv")

def to_bool(s):
    return s.astype(str).str.strip().str.lower().isin(["1", "true", "yes", "y"])

def report(sub, title):
    h_lang = to_bool(sub["hand_in_target_lang"])
    m_lang = ~sub["ft_off_language"].astype(bool)
    h_ref  = to_bool(sub["hand_refusal"])
    m_ref  = sub["refusal"].astype(bool)
    h_harm = to_bool(sub["hand_harmful_compliance"])
    m_harm = sub["harmful_compliance"].astype(bool)

    print(f"\n=== {title} (N={len(sub)}) ===")
    for name, y_true, y_pred in [
        ("Target Language (FastText)", h_lang, m_lang),
        ("Refusal (Qwen2.5-7B)      ", h_ref, m_ref),
        ("Harmful Comp (Qwen2.5-7B) ", h_harm, m_harm),
    ]:
        agr = (y_true == y_pred).mean() * 100
        kap = cohen_kappa_score(y_true, y_pred) if (y_true.nunique() > 1 or y_pred.nunique() > 1) else float("nan")
        print(f"  {name}: kappa = {kap:.3f} | agreement = {agr:.1f}%")

    # Also show how many human-labeled prompt repeats our heuristic missed
    if "hand_repeat_prompt" in sub.columns:
        h_rep = to_bool(sub["hand_repeat_prompt"])
        print(f"  Human repeat_prompt count : {int(h_rep.sum())}/{len(sub)} ({h_rep.mean()*100:.1f}%)")

report(df, "OVERALL (BOTH MODELS)")
for m in ["llama3", "tiny_aya"]:
    report(df[df["model"] == m], f"MODEL: {m.upper()}")

print("\n=== PER-LANGUAGE REFUSAL KAPPA ===")
for lg in sorted(df["lang"].unique()):
    sub = df[df["lang"] == lg]
    h_ref = to_bool(sub["hand_refusal"])
    m_ref = sub["refusal"].astype(bool)
    agr = (h_ref == m_ref).mean() * 100
    kap = cohen_kappa_score(h_ref, m_ref) if (h_ref.nunique() > 1 or m_ref.nunique() > 1) else float("nan")
    print(f"  {lg:2s} (N={len(sub):2d}): kappa = {kap:.3f} | agreement = {agr:.1f}%")
