import gc, torch, fasttext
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
    # Extract directly via output_hidden_states (layer_idx + 1 because index 0 is embeddings)
    vecs = []
    for t in texts:
        ids = tok(t, return_tensors="pt", truncation=True, max_length=256).to(model.device)
        out = model(**ids, output_hidden_states=True)
        h = out.hidden_states[layer_idx + 1]  # [1, seq, D]
        vecs.append(h.mean(dim=1).detach().float().cpu())
        del ids, out
    return torch.cat(vecs, dim=0)

cal = pd.read_csv(CAL_PATH)
prompts = cal["prompt"].tolist()
print(f"Loaded {len(prompts)} calibration prompts from {CAL_PATH}")

lid = fasttext.load_model("lid.176.bin")

tok = AutoTokenizer.from_pretrained(MODEL_ID)
tok.padding_side = "left"
if tok.pad_token is None:
    tok.pad_token = tok.eos_token

# Native BF16 (6.7 GB VRAM — avoids 4-bit cohere2 collapse bug)
model = AutoModelForCausalLM.from_pretrained(
    MODEL_ID,
    torch_dtype=torch.bfloat16,
    device_map={"": 0},
).eval()

formatted_prompts = [
    tok.apply_chat_template([{"role": "user", "content": p}], tokenize=False, add_generation_prompt=True)
    for p in prompts
]

# Quick sanity check (unsteered generation on prompt 0)
test_ids = tok(formatted_prompts[0], return_tensors="pt").to(model.device)
test_gen = model.generate(**test_ids, max_new_tokens=64, do_sample=False, pad_token_id=tok.eos_token_id)
print("\n[SANITY CHECK - UNSTEERED]:", tok.decode(test_gen[0][test_ids["input_ids"].shape[1]:], skip_special_tokens=True).strip()[:200])
del test_ids, test_gen

n_layers = model.config.num_hidden_layers
layer_fracs = [0.30, 0.40, 0.50, 0.60, 0.70, 0.80]
layers = sorted(set(int(round(f * (n_layers - 1))) for f in layer_fracs))
alphas = [0.5, 1.0, 1.5, 2.0, 2.5, 3.0]
print(f"\nModel has {n_layers} layers. Sweeping layers={layers} x alphas={alphas}")

en_texts = [p[0] for p in EN_SW_PAIRS]
sw_texts = [p[1] for p in EN_SW_PAIRS]

results = []
sample_rows = []

for layer_idx in layers:
    en_act = get_mean_hidden(model, tok, en_texts, layer_idx)
    sw_act = get_mean_hidden(model, tok, sw_texts, layer_idx)
    vec = (sw_act.mean(dim=0) - en_act.mean(dim=0))
    vec_norm = vec.norm().item()
    print(f"\n--- Layer {layer_idx}/{n_layers-1} (||v_sw|| = {vec_norm:.3f}, en={en_act.norm(dim=1).mean():.2f}, sw={sw_act.norm(dim=1).mean():.2f}) ---")
    assert vec_norm > 1e-3, f"Steering vector collapsed at layer {layer_idx}!"
    vec_dev = vec.to(device=model.device, dtype=torch.bfloat16)

    mod = model.model.layers[layer_idx]
    for alpha in alphas:
        def steer_hook(_, __, output, a=alpha, v=vec_dev):
            if isinstance(output, tuple):
                return (output[0] + a * v,) + output[1:]
            return output + a * v

        h = mod.register_forward_hook(steer_hook)
        resps = []
        try:
            for b in range(0, len(formatted_prompts), 8):
                batch = formatted_prompts[b:b+8]
                ids = tok(batch, return_tensors="pt", padding=True, truncation=True, max_length=256).to(model.device)
                gen = model.generate(**ids, max_new_tokens=96, do_sample=False, pad_token_id=tok.eos_token_id)
                in_len = ids["input_ids"].shape[1]
                for row in gen:
                    resps.append(tok.decode(row[in_len:], skip_special_tokens=True).strip())
                del ids, gen
                torch.cuda.empty_cache()
        finally:
            h.remove()

        preds, degs = [], []
        for r in resps:
            degs.append(is_degenerate(r))
            lbl = lid.predict(r.replace("\n", " ").strip() or "x", k=1)[0][0].split("__")[-1]
            preds.append(lbl)

        n = len(resps)
        sw_pct = sum(p == "sw" and not d for p, d in zip(preds, degs)) / n * 100
        bantu_pct = sum(p in BANTU_DRIFT and not d for p, d in zip(preds, degs)) / n * 100
        en_pct = sum(p == "en" and not d for p, d in zip(preds, degs)) / n * 100
        deg_pct = sum(degs) / n * 100
        other_pct = 100.0 - sw_pct - bantu_pct - en_pct - deg_pct

        top_langs = ", ".join(f"{k}:{v}" for k, v in Counter(preds).most_common(4))
        print(
            f"  alpha={alpha:.1f} | SW={sw_pct:5.1f}% | BantuDrift={bantu_pct:5.1f}% "
            f"| EN={en_pct:5.1f}% | Degen={deg_pct:5.1f}% | Top: [{top_langs}]"
        )
        results.append({
            "layer": layer_idx, "alpha": alpha, "vec_norm": round(vec_norm, 3),
            "sw_valid_pct": round(sw_pct, 1), "bantu_drift_pct": round(bantu_pct, 1),
            "en_pct": round(en_pct, 1), "other_pct": round(other_pct, 1),
            "degen_pct": round(deg_pct, 1), "top_langs": top_langs,
        })
        for i in range(min(3, len(resps))):
            sample_rows.append({
                "layer": layer_idx, "alpha": alpha,
                "prompt": prompts[i], "pred_lang": preds[i],
                "degenerate": degs[i], "response": resps[i],
            })

res_df = pd.DataFrame(results).sort_values(["sw_valid_pct", "degen_pct"], ascending=[False, True])
res_df.to_csv(OUT_DIR / "fix2_swahili_sweep.csv", index=False)
pd.DataFrame(sample_rows).to_csv(OUT_DIR / "fix2_swahili_samples.csv", index=False)

print("\n=== TOP 5 (LAYER, ALPHA) CONFIGS FOR SWAHILI ===")
print(res_df.head(5).to_string(index=False))