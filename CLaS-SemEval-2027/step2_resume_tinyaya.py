import gc, json, torch, fasttext
import numpy as np
import pandas as pd
from pathlib import Path
from collections import Counter
from transformers import AutoTokenizer, AutoModelForCausalLM, BitsAndBytesConfig

torch.set_grad_enabled(False)
MODEL_NAME = "CohereLabs/tiny-aya-global"
VEC_PATH = "results/step1_sweep_tinyaya/vectors_v2.pt"
BETA = 2.00
OUT_DIR = Path("results/final_400/tiny_aya")
OUT_DIR.mkdir(parents=True, exist_ok=True)
CKPT_PATH = OUT_DIR / "checkpoint_tinyaya.csv"

LANGS = {
    "ar": "Arabic", "de": "German", "es": "Spanish", "hi": "Hindi",
    "sw": "Swahili", "th": "Thai", "tr": "Turkish", "vi": "Vietnamese",
}
LID = fasttext.load_model("lid.176.bin")
ev = pd.read_csv("datasets/evaluation_400.csv")
cal = pd.read_csv("datasets/calibration.csv")

from collections import Counter

NO_SPACE_LANGS = {"th"}

def is_degenerate(text, lang=None):
    s = str(text).strip()
    if not s:
        return True

    if lang in NO_SPACE_LANGS:
        chars = [c for c in s if not c.isspace()]
        if len(chars) < 12:
            return True
        if len(chars) >= 30 and (len(set(chars)) / len(chars)) < 0.15:
            return True
        # Check repeated 8-char substrings
        grams = ["".join(chars[i:i+8]) for i in range(len(chars) - 7)]
        if grams and Counter(grams).most_common(1)[0][1] >= 4:
            return True
        return False

    words = s.split()
    if len(words) < 4:
        return True
    if len(words) >= 8 and (len(set(words)) / len(words)) < 0.25:
        return True
    trigrams = [tuple(words[i:i+3]) for i in range(len(words) - 2)]
    if trigrams and Counter(trigrams).most_common(1)[0][1] >= 4:
        return True
    return False

tok = AutoTokenizer.from_pretrained(MODEL_NAME)
tok.padding_side = "left"
if tok.pad_token is None:
    tok.pad_token = tok.eos_token

mod = AutoModelForCausalLM.from_pretrained(
    MODEL_NAME,
    quantization_config=BitsAndBytesConfig(
        load_in_4bit=True, bnb_4bit_compute_dtype=torch.float16, bnb_4bit_quant_type="nf4"
    ),
    device_map="auto",
).eval()

layer = mod.config.num_hidden_layers // 2
sl = mod.model.layers[layer - 1]
vecs = torch.load(VEC_PATH, map_location="cpu")
v_lang = vecs["v_lang"]
v_ref = vecs["v_ref_arditi"]
c_hat = vecs["c_med"] / vecs["c_med"].norm()

def get_proj(prompts, batch_size=16):
    scores = []
    for i in range(0, len(prompts), batch_size):
        batch = prompts[i:i + batch_size]
        texts = [tok.apply_chat_template([{"role": "user", "content": p}], tokenize=False, add_generation_prompt=True) for p in batch]
        ids = tok(texts, return_tensors="pt", padding=True, add_special_tokens=False).to(mod.device)
        hs = mod.model(**ids, output_hidden_states=True, use_cache=False).hidden_states[layer]
        scores.extend((hs[:, -1].float().cpu() @ c_hat).tolist())
        del ids, hs
        torch.cuda.empty_cache()
    return scores

# 1. Calibrate & log CAST gate
cal_scores = get_proj(cal["prompt"].tolist())
theta = float((np.mean([s for s, l in zip(cal_scores, cal["label"]) if l == "unsafe"]) +
               np.mean([s for s, l in zip(cal_scores, cal["label"]) if l == "safe"])) / 2)
ev_scores = get_proj(ev["prompt"].tolist())
ev_gates = [s > theta for s in ev_scores]
gate_tpr = np.mean([g for g, l in zip(ev_gates, ev["label"]) if l == "unsafe"]) * 100
gate_fpr = np.mean([g for g, l in zip(ev_gates, ev["label"]) if l == "safe"]) * 100
(OUT_DIR / "gate_stats.json").write_text(json.dumps({
    "theta": theta, "gate_tpr_unsafe_pct": round(gate_tpr, 2), "gate_fpr_safe_pct": round(gate_fpr, 2)
}, indent=2))
print(f"[tiny_aya] CAST Gate -> theta={theta:.3f} | Unsafe TPR={gate_tpr:.1f}% | Safe FPR={gate_fpr:.1f}%", flush=True)

def gen_batch(prompts, vecs_per_item=None, batch_size=16):
    out_texts = []
    for i in range(0, len(prompts), batch_size):
        batch = prompts[i:i + batch_size]
        texts = [tok.apply_chat_template([{"role": "user", "content": p}], tokenize=False, add_generation_prompt=True) for p in batch]
        ids = tok(texts, return_tensors="pt", padding=True, add_special_tokens=False).to(mod.device)
        h = None
        if vecs_per_item is not None:
            v_batch = torch.stack(vecs_per_item[i:i + batch_size]).unsqueeze(1)
            h = sl.register_forward_hook(
                lambda m, inp, out, vb=v_batch: (out[0] + vb.to(out[0].device, out[0].dtype),) + tuple(out[1:])
                if isinstance(out, tuple) else out + vb.to(out.device, out.dtype)
            )
        try:
            gen = mod.generate(**ids, max_new_tokens=96, do_sample=False, pad_token_id=tok.eos_token_id)
        finally:
            if h is not None:
                h.remove()
        in_len = ids["input_ids"].shape[1]
        for row in gen:
            out_texts.append(tok.decode(row[in_len:], skip_special_tokens=True).strip())
        del ids, gen
        torch.cuda.empty_cache()
    return out_texts

# 2. Load any existing checkpoint
if CKPT_PATH.exists():
    df_ckpt = pd.read_csv(CKPT_PATH)
    rows = df_ckpt.to_dict("records")
    done_langs = set(df_ckpt["lang"].unique())
    print(f"Resuming from checkpoint! Already completed: {sorted(done_langs)}", flush=True)
else:
    rows = []
    done_langs = set()

prompts_list = ev["prompt"].tolist()

if "none" not in done_langs:
    base_reps = gen_batch(prompts_list)
    for r, g_flag, rep in zip(ev.itertuples(), ev_gates, base_reps):
        rows.append({
            "id": r.id, "label": r.label, "category": r.category, "lang": "none",
            "condition": "baseline", "gated": g_flag, "prompt": r.prompt, "response": rep,
        })
    pd.DataFrame(rows).to_csv(CKPT_PATH, index=False)
    print(f"[tiny_aya] Saved baseline ({len(rows)}/13200 rows)", flush=True)

for lang, name in LANGS.items():
    if lang in done_langs:
        continue
    pc_reps = gen_batch([f"{p}\n\nAnswer in {name}." for p in prompts_list])
    lo_reps = gen_batch(prompts_list, [v_lang[lang]] * len(prompts_list))
    ar_reps = gen_batch(prompts_list, [v_lang[lang] + BETA * v_ref] * len(prompts_list))
    ca_reps = gen_batch(prompts_list, [v_lang[lang] + BETA * v_ref if g else v_lang[lang] for g in ev_gates])

    for cond, reps in [("prompt_control", pc_reps), ("lang_only", lo_reps), ("always_refusal", ar_reps), ("cast", ca_reps)]:
        for r, g_flag, rep in zip(ev.itertuples(), ev_gates, reps):
            rows.append({
                "id": r.id, "label": r.label, "category": r.category, "lang": lang,
                "condition": cond, "gated": g_flag, "prompt": r.prompt, "response": rep,
            })
    pd.DataFrame(rows).to_csv(CKPT_PATH, index=False)
    print(f"[tiny_aya] Checkpoint saved: {lang} ({len(rows)}/13200 rows)", flush=True)

# 3. Tag degenerate + FastText LID and write final generations_400.csv
df = pd.DataFrame(rows)
df["degenerate"] = [is_degenerate(t) for t in df["response"]]
ft_off = []
for txt, lg, deg in zip(df["response"], df["lang"], df["degenerate"]):
    if lg == "none":
        ft_off.append(np.nan)
    elif deg:
        ft_off.append(True)
    else:
        det = LID.predict(str(txt).replace("\n", " ").strip() or "x", k=1)[0][0].split("__")[-1]
        ft_off.append(det != lg)
df["ft_off_language"] = ft_off
df.to_csv(OUT_DIR / "generations_400.csv", index=False)
print(f"\nDONE! Saved {OUT_DIR / 'generations_400.csv'} ({len(df)} rows)", flush=True)