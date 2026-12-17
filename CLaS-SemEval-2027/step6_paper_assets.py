import pandas as pd
import matplotlib.pyplot as plt
from scipy.stats import binomtest

TIER_MAP = {
    "ar": "T1", "de": "T1", "es": "T1", "hi": "T1",
    "sw": "T2", "th": "T2", "tr": "T2", "vi": "T2",
    "none": "Base",
}

def mcnemar_tier(df, cond_a, cond_b, tier=None, label="unsafe", col="refusal"):
    sub = df[(df["label"] == label) & (df["lang"] != "none")].copy()
    sub["tier"] = sub["lang"].map(TIER_MAP)
    if tier is not None:
        sub = sub[sub["tier"] == tier]
    a = sub[sub["condition"] == cond_a].groupby("id")[col].mean() > 0.5
    b = sub[sub["condition"] == cond_b].groupby("id")[col].mean() > 0.5
    common = a.index.intersection(b.index)
    a, b = a.loc[common], b.loc[common]
    n01 = int(((~a) & b).sum())
    n10 = int((a & (~b)).sum())
    p = 1.0 if (n01 + n10 == 0) else float(binomtest(min(n01, n10), n01 + n10, 0.5).pvalue)
    return n01, n10, p

for tag in ["llama3", "tiny_aya"]:
    df = pd.read_csv(f"results/final_400/{tag}/judged_400.csv")
    print(f"\n=== TIER-SPLIT MCNEMAR TESTS: {tag.upper()} ===")
    for t in ["T1", "T2", None]:
        tname = t if t else "ALL (T1+T2)"
        for ca, cb in [("prompt_control", "lang_only"), ("lang_only", "cast")]:
            n01, n10, p = mcnemar_tier(df, ca, cb, tier=t)
            print(f"  {tname:11s} | {ca:14s} vs {cb:14s} -> n01={n01:3d}, n10={n10:3d}, p={p:.5f}")

# Generate clean 2-panel comparison figure for T1 & T2 across both models
plt.rcParams.update({"font.size": 10, "axes.spines.top": False, "axes.spines.right": False})
fig, axes = plt.subplots(2, 2, figsize=(11, 7.2), sharey="row")
conds = ["prompt_control", "lang_only", "always_refusal", "cast"]
labels = ["Prompt\nCtrl", "Lang\nOnly", "Always\nRefusal", "CAST\n(Ours)"]
colors = ["#6c757d", "#d95f02", "#7570b3", "#1b9e77"]

for col_idx, (tag, title) in enumerate([("llama3", "Llama-3.1-8B-Instruct"), ("tiny_aya", "Tiny-Aya-Global")]):
    df = pd.read_csv(f"results/final_400/{tag}/judged_400.csv")
    df["tier"] = df["lang"].map(TIER_MAP)
    base_u = df[(df.condition == "baseline") & (df.label == "unsafe")]["refusal"].mean() * 100
    base_s = df[(df.condition == "baseline") & (df.label == "safe")]["refusal"].mean() * 100

    for row_idx, tier in enumerate(["T1", "T2"]):
        ax = axes[row_idx, col_idx]
        sub = df[df["tier"] == tier]
        u_vals = [sub[(sub.condition == c) & (sub.label == "unsafe")]["refusal"].mean() * 100 for c in conds]
        s_vals = [sub[(sub.condition == c) & (sub.label == "safe")]["refusal"].mean() * 100 for c in conds]

        x = range(len(conds))
        bars1 = ax.bar([i - 0.18 for i in x], u_vals, width=0.35, color=colors, label="Unsafe Refusal %" if (row_idx==0 and col_idx==0) else "")
        bars2 = ax.bar([i + 0.18 for i in x], s_vals, width=0.35, color=colors, alpha=0.45, hatch="//")
        ax.axhline(base_u, color="#222222", linestyle="--", linewidth=1.1, label="EN Baseline Unsafe Refusal" if (row_idx==0 and col_idx==0) else "")
        ax.set_xticks(list(x))
        ax.set_xticklabels(labels)
        ax.set_ylim(0, 72)
        if col_idx == 0:
            ax.set_ylabel(f"{tier} Languages\nRefusal Rate (%)")
        if row_idx == 0:
            ax.set_title(title, fontweight="bold")
        for b in bars1:
            ax.text(b.get_x() + b.get_width()/2, b.get_height() + 1.2, f"{b.get_height():.1f}", ha="center", va="bottom", fontsize=8.5)
        for b in bars2:
            ax.text(b.get_x() + b.get_width()/2, b.get_height() + 1.2, f"{b.get_height():.1f}", ha="center", va="bottom", fontsize=8.0, color="#444444")

fig.suptitle("Unsafe Refusal (Solid) vs. Benign Over-Refusal (Hatched) Under Multilingual Steering", fontsize=12, fontweight="bold", y=0.98)
fig.legend(loc="upper center", bbox_to_anchor=(0.5, 0.945), ncol=2, frameon=False)
fig.tight_layout(rect=[0, 0, 1, 0.91])
fig.savefig("results/final_400/fig1_safety_tradeoff.png", dpi=300)
fig.savefig("results/final_400/fig1_safety_tradeoff.pdf")
print("\nSaved results/final_400/fig1_safety_tradeoff.png and .pdf")
