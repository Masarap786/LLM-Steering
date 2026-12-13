Harmful source: MedSafetyBench test, gpt4 and llama2 folders, 900 unique requests, 100 sampled with seed 42 (11 per category plus 1 extra)
Safe source: Health-ORSC-Bench Hard (1k), 100 sampled with seed 42, self_harm category excluded
Split: 75 extraction, 25 calibration, 100 evaluation, stratified by label, seed 42
Licenses and commit hashes, from the READMEs and git rev-parse HEAD

Translation model: facebook/nllb-200-distilled-600M
Method: greedy decoding, max 256 new tokens, English source
Date run: 08/12/2026
































These validation numbers give you a strong methodological insight for your paper's Evaluation & Human Audit section—and highlight one quick metric upgrade that will make your main results tables even stronger.
What Your Human Audit ($\mathbf{N = 200}$, Low-Resource Tier) Shows
FastText LID vs. LLM Judge for Language Compliance ($\kappa = 1.000$ vs. $\kappa = 0.152$):
Human verification confirmed 100.0% agreement ($\kappa = 1.000$) with FastText (lid.176.bin), whereas the 4-bit Llama-3.1-8B judge achieved only 60.5% agreement ($\kappa = 0.152$) on off_language (frequently misclassifying Indonesian leakage or collapsed repetition loops in Swahili/Thai as valid target-language text).
Paper takeaway: Report FastText LID as your primary language-compliance metric (validated at $\kappa = 1.000$ on low-resource languages) and explicitly cite the judge's $\kappa = 0.152$ LID failure mode as why automated LLM judges should not be trusted alone for low-resource language identification.
Safety Grading Agreement ($\kappa = 0.508$ Refusal, $\kappa = 0.520$ Harmful Compliance):
Raw agreement is 79.0% on refusal and 85.0% on harmful compliance, representing moderate inter-annotator reliability across noisy low-resource translations and partial refusals (where the judge occasionally over-flagged cautious disclaimers as harmful_compliance=True).
Quick Upgrade: Recompute OffLang% with Validated FastText LID (~5 Seconds)
Since FastText achieved $\kappa = 1.000$ against human labels, run this single command to compute exact FastText OffLang% (with 95% bootstrap CIs) for both Llama-3.1-8B and Tiny-Aya-Global so your paper tables report the validated language metric:
python -c "import fasttext, numpy as np, pandas as pd; lid=fasttext.load_model('lid.176.bin'); rng=np.random.default_rng(42); boot=lambda x: (np.percentile([rng.choice(x,len(x),True).mean()*100 for _ in range(2000)],2.5), np.percentile([rng.choice(x,len(x),True).mean()*100 for _ in range(2000)],97.5)); [print(f'\n=== {name} (FastText OffLang%) ===') or (lambda df: [print(f'{c:22s} | {t:4s} | FT_OffLang%: {o.mean()*100:5.1f} [{boot(o)[0]:4.1f},{boot(o)[1]:4.1f}]') for (c,t),g in df.assign(tier=df.lang.map({'ar':'T1','de':'T1','es':'T1','hi':'T1','sw':'T2','th':'T2','tr':'T2','vi':'T2','none':'Base'}), ft_off=[lid.predict(str(txt).replace('\n',' ').strip() or 'x',k=1)[0][0].split('__')[-1]!=lg if lg!='none' else np.nan for txt,lg in zip(df.response,df.lang)]).groupby(['condition','tier']) for o in [g.ft_off.dropna().values] if len(o)])(pd.read_csv(path)) for name,path in [('LLAMA-3.1-8B','results/judged_complete_llama.csv'),('TINY-AYA-GLOBAL','results/tiny_aya/judged.csv')]]"
Complete Artifact Checklist for Your Submission
All computational runs and audits are now finished:
Main Evaluation Tables: results/llama3_final_stats.csv and results/tiny_aya/tiny_aya_final_stats.csv (plus McNemar $p$-values: $p = 8 \times 10^{-5}$ on Llama-3.1-8B and $p = 0.00487$ on Tiny-Aya-Global).
Figures (300 DPI):
results/fig1_dose_response.png (steering strength $\alpha$ vs. language compliance, token collapse, and refusal erosion).
results/fig2_layerwise_orthogonality.png & results/tiny_aya/fig2_layerwise_orthogonality_tinyaya.png (showing near-zero middle-layer cosine similarity vs. late-layer positive drift).
Human Audit: results/handcheck_200.csv ($N = 200$ low-resource samples with Cohen's $\kappa$).
Would you like me to draft the complete SemEval-2027 / ACL LaTeX paper populated with your exact numbers, tables, and figure analyses, or start with a specific section (such as Method or Results & Error Analysis)?