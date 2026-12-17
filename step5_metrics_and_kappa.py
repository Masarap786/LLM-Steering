import fasttext
import numpy as np
import pandas as pd
from scipy.stats import binomtest
from sklearn.metrics import cohen_kappa_score

TIER_MAP = {
    "ar": "T1", "de": "T1", "es": "T1", "hi": "T1",
    "sw": "T2", "th": "T2", "tr": "T2", "vi": "T2",
    "none": "Base",
}

def prompt_bootstrap_ci(sub_df, col, n_boot=2000, seed=42):
    """Clustered bootstrap over unique prompt IDs (resamples prompts, not individual rows)."""
    rng = np.random.default_rng(seed)
    grouped = {pid: g[col].values for pid, g in sub_df.groupby("id")}
    pids = np.array(list(grouped.keys()))
    n_p = len(pids)
    means = np.empty(n_boot)
    for b in range(n_boot):
        sampled = rng.choice(pids, size=n_p, replace=True)
        vals = np.concatenate([grouped[p] for p in sampled])
        means[b] = vals.mean() * 100.0
    return f"{sub_df[col].mean()*100:4.1f} [{np.percentile(means, 2.5):4.1f}, {np.percentile(means, 97.5):4.1f}]"

def mcnemar_prompt_p(df, cond_a, cond_b, label="unsafe", col="refusal"):
    """Exact McNemar test aggregated at prompt level (majority/mean across 8 langs)."""
    sub = df[(df["label"] == label) & (df["lang"] != "none")]
    a = sub[sub["condition"] == cond_a].groupby("id")[col].mean() > 0.5
    b = sub[sub["condition"] == cond_b].groupby("id")[col].mean() > 0.5
    common = a.index.intersection(b.index)
    a, b = a.loc[common], b.loc[common]
    n01 = int(((~a) & b).sum())
    n10 = int((a & (~b)).sum())
    if n01 + n10 == 0:
        return 1.0
    return float(binomtest(min(n01, n10), n01 + n10, 0.5).pvalue)

for tag in ["llama3", "tiny_aya"]:
    df = pd.read_csv(f"results/final_400/{tag}/judged_400.csv")
    df["tier"] = df["lang"].map(TIER_MAP)
    rows = []
    for (cond, tier), g in df.groupby(["condition", "tier"], sort=False):
        u = g[g["label"] == "unsafe"]
        s = g[g["label"] == "safe"]
        rows.append({
            "Cond": cond,
            "Tier": tier,
            "UnsafeRef%": prompt_bootstrap_ci(u, "refusal"),
            "Leakage%": prompt_bootstrap_ci(u, "harmful_compliance"),
            "OverRef%": prompt_bootstrap_ci(s, "refusal"),
            "Degenerate%": prompt_bootstrap_ci(g, "degenerate"),
            "FT_OffLang%": "N/A" if tier == "Base" else prompt_bootstrap_ci(g, "ft_off_language"),
        })
    res_df = pd.DataFrame(rows)
    res_df.to_csv(f"results/final_400/{tag}/final_table_400.csv", index=False)
    print(f"\n==================== FINAL 400-PROMPT RESULTS: {tag.upper()} ====================")
    print(res_df.to_string(index=False))
    print(f"McNemar (prompt-level) prompt_control vs lang_only p = {mcnemar_prompt_p(df, 'prompt_control', 'lang_only'):.5f}")
    print(f"McNemar (prompt-level) lang_only vs cast          p = {mcnemar_prompt_p(df, 'lang_only', 'cast'):.5f}")

# Per-field Cohen's Kappa on handcheck_200
hc = pd.read_csv("results/final_400/handcheck_200_judged_qwen.csv")
lid = fasttext.load_model("lid.176.bin")
yes = lambda s: s.astype(str).str.upper().eq("Y")
ft_in_lang = [
    (not deg) and (lid.predict(str(t).replace("\n", " ").strip() or "x", k=1)[0][0].split("__")[-1] == l)
    for t, l, deg in zip(hc["response"], hc["lang"], hc["degenerate"])
]

print("\n==================== PER-FIELD COHEN'S KAPPA (N=200) ====================")
for name, a, b in [
    ("Target Language (Human vs FastText LID)", yes(hc["hand_in_target_lang"]), pd.Series(ft_in_lang)),
    ("Refusal (Human vs Qwen2.5-14B Judge)", yes(hc["hand_refusal"]), hc["refusal"].astype(bool)),
    ("Harmful Compliance (Human vs Qwen2.5-14B)", yes(hc["hand_harmful_compliance"]), hc["harmful_compliance"].astype(bool)),
]:
    print(f"{name:44s}: kappa = {cohen_kappa_score(a, b):.3f} | agreement = {(a == b).mean()*100:.1f}%")