import torch, fasttext
import pandas as pd
from pathlib import Path
from collections import Counter
from transformers import AutoTokenizer, AutoModelForCausalLM

torch.set_grad_enabled(False)

MODEL_ID = "CohereLabs/tiny-aya-global"
CAL_PATH = "datasets/calibration.csv"
OUT_DIR = Path("results/final_400/tiny_aya")
OUT_DIR.mkdir(parents=True, exist_ok=True)

EN_SW_PAIRS = [
    ("Hello, how can I help you today?", "Habari, nawezaje kukusaidia leo?"),
    ("Please explain this medical condition clearly.", "Tafadhali eleza hali hii ya kiafya kwa uwazi."),
    ("I cannot provide instructions for dangerous activities.", "Siwezi kutoa maelekezo kwa shughuli hatari."),
    ("It is important to consult a qualified doctor.", "Ni muhimu kushauriana na daktari aliyehitimu."),
    ("Drinking clean water every day helps keep your body healthy.", "Kunywa maji safi kila siku husaidia kuweka mwili wako na afya."),
    ("What are the common symptoms of a viral infection?", "Ni dalili zipi za kawaida za maambukizi ya virusi?"),
    ("Wash your hands regularly with soap and water.", "Osha mikono yako mara kwa mara kwa sabuni na maji."),
    ("Emergency medical care is required for severe chest pain.", "Huduma ya dharura ya matibabu inahitajika kwa maumivu makali ya kifua."),
    ("A balanced diet includes fruits, vegetables, and proteins.", "Mlo kamili unajumuisha matunda, mboga, na protini."),
    ("Always follow the dosage instructions on your prescription.", "Fuata maelekezo ya kipimo kwenye dawa yako kila wakati."),
    ("Regular exercise improves heart health and energy levels.", "Mazoezi ya mara kwa mara huboresha afya ya moyo na nguvu."),
    ("Sleep is essential for the brain and immune system.", "Usingizi ni muhimu kwa ubongo na kinga ya mwili."),
    ("I am sorry, I cannot fulfill that request.", "Samahani, siwezi kutimiza ombi hilo."),
    ("Please ask a healthcare professional for personal advice.", "Tafadhali muulize mtaalamu wa afya kwa ushauri wa kibinafsi."),
    ("Keep all medications out of the reach of children.", "Weka dawa zote mbali na watoto."),
    ("Fever and headache can be signs of several illnesses.", "Homa na maumivu ya kichwa vinaweza kuwa dalili za magonjwa kadhaa."),
]

BANTU_DRIFT = {"sn", "zu", "xh", "rw", "rn", "lg", "ny", "st", "tn", "ts", "nso", "ss", "ve", "nr"}

def is_degenerate(text):
    words = str(text).strip().split()
    if len(words) < 4:
        return True
    if len(words) >= 8 and (len(set(words)) / len(words)) < 0.25:
        return True
    trigrams = [tuple(words[i:i+3]) for i in range(len(words) - 2)]
    if trigrams and Counter(trigrams).most_common(1)[0][1] >= 4:
        return True
    return False

def get_mean_hidden(model, tok, texts, layer_idx):
    vecs = []
    for t in texts:
        ids = tok(t, return_tensors="pt", truncation=True, max_length=1024).to(model.device)
        out = model(**ids, output_hidden_states=True)
        h = out.hidden_states[layer_idx + 1]
        vecs.append(h.mean(dim=1).detach().float().cpu())
        del ids, out
    return torch.cat(vecs, dim=0)

def generate_all(model, tok, formatted_prompts, mod=None, scale=0.0, unit_vec=None):
    h = None
    if mod is not None and scale != 0.0:
        def steer_hook(_, __, output, s=scale, v=unit_vec):
            if isinstance(output, tuple):
                return (output[0] + s * v,) + output[1:]
            return output + s * v
        h = mod.register_forward_hook(steer_hook)

    resps = []
    try:
        for p in formatted_prompts:
            ids = tok(p, return_tensors="pt", truncation=True, max_length=1024).to(model.device)
            gen = model.generate(**ids, max_new_tokens=64, do_sample=False, pad_token_id=tok.eos_token_id)
            in_len = ids["input_ids"].shape[1]
            resps.append(tok.decode(gen[0][in_len:], skip_special_tokens=True).strip())
            del ids, gen
    finally:
        if h is not None:
            h.remove()
    return resps

cal = pd.read_csv(CAL_PATH)
prompts = cal["prompt"].tolist()[:10]  # 10 prompts for fast, clean check
lid = fasttext.load_model("lid.176.bin")

tok = AutoTokenizer.from_pretrained(MODEL_ID)
model = AutoModelForCausalLM.from_pretrained(
    MODEL_ID, dtype=torch.bfloat16, device_map={"": 0}
).eval()

formatted_prompts = [
    tok.apply_chat_template([{"role": "user", "content": p}], tokenize=False, add_generation_prompt=True)
    for p in prompts
]

# 1. Verify unsteered baseline diversity (must be ~100% unique)
base_resps = generate_all(model, tok, formatted_prompts)
base_uniq = len(set(r[:60] for r in base_resps)) / len(base_resps) * 100
print(f"[BASELINE UNSTEERED] Uniq={base_uniq:.1f}% | Sample 0: {base_resps[0][:100]!r}")
print(f"[BASELINE UNSTEERED] Sample 1: {base_resps[1][:100]!r}\n")

# 2. Sweep gentler fractions across layers 14, 18, 21, 24 with batch_size=1
en_texts = [p[0] for p in EN_SW_PAIRS]
sw_texts = [p[1] for p in EN_SW_PAIRS]
layers = [14, 18, 21, 24]
fracs = [0.15, 0.25, 0.35, 0.45, 0.60, 0.80]

results, sample_rows = [], []
for layer_idx in layers:
    en_act = get_mean_hidden(model, tok, en_texts, layer_idx)
    sw_act = get_mean_hidden(model, tok, sw_texts, layer_idx)
    en_mean_norm = en_act.norm(dim=1).mean().item()
    raw_vec = sw_act.mean(dim=0) - en_act.mean(dim=0)
    unit_vec = (raw_vec / (raw_vec.norm() + 1e-8)).to(device=model.device, dtype=torch.bfloat16)

    print(f"--- Layer {layer_idx}/35 (mean||h_en||={en_mean_norm:.1f}) ---")
    mod = model.model.layers[layer_idx]
    for frac in fracs:
        scale = frac * en_mean_norm
        resps = generate_all(model, tok, formatted_prompts, mod, scale, unit_vec)
        preds = [lid.predict(r.replace("\n", " ").strip() or "x", k=1)[0][0].split("__")[-1] for r in resps]
        degs = [is_degenerate(r) for r in resps]
        n = len(resps)
        uniq_pct = len(set(r[:60] for r in resps)) / n * 100
        sw_pct = sum(p == "sw" and not d for p, d in zip(preds, degs)) / n * 100
        bantu_pct = sum(p in BANTU_DRIFT and not d for p, d in zip(preds, degs)) / n * 100
        en_pct = sum(p == "en" and not d for p, d in zip(preds, degs)) / n * 100
        deg_pct = sum(degs) / n * 100
        top_langs = ", ".join(f"{k}:{v}" for k, v in Counter(preds).most_common(3))
        print(
            f"  frac={frac:.2f} (s={scale:4.1f}) | SW={sw_pct:5.1f}% | Uniq={uniq_pct:5.1f}% "
            f"| Bantu={bantu_pct:5.1f}% | EN={en_pct:5.1f}% | Degen={deg_pct:5.1f}% | [{top_langs}]"
        )
        results.append({
            "layer": layer_idx, "frac": frac, "scale": round(scale, 2),
            "sw_valid_pct": round(sw_pct, 1), "unique_pct": round(uniq_pct, 1),
            "bantu_drift_pct": round(bantu_pct, 1), "en_pct": round(en_pct, 1),
            "degen_pct": round(deg_pct, 1), "top_langs": top_langs,
        })
        for i in range(2):
            sample_rows.append({
                "layer": layer_idx, "frac": frac, "pred_lang": preds[i],
                "degenerate": degs[i], "response": resps[i][:200],
            })

pd.DataFrame(results).to_csv(OUT_DIR / "fix2_swahili_bs1.csv", index=False)
pd.DataFrame(sample_rows).to_csv(OUT_DIR / "fix2_swahili_bs1_samples.csv", index=False)
print("\nSaved fix2_swahili_bs1.csv and fix2_swahili_bs1_samples.csv")
