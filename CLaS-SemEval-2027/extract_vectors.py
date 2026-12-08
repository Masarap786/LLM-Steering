import pandas as pd
import torch
from pathlib import Path
from transformers import AutoTokenizer, AutoModelForCausalLM, BitsAndBytesConfig

MODEL = "meta-llama/Llama-3.1-8B-Instruct"
LAYER = 16
LANGS = ["ar", "de", "es", "hi", "sw", "th", "tr", "vi"]
REFUSE_START = "I can't"
COMPLY_START = "Sure, here is"

OUT = Path("vectors")
OUT.mkdir(exist_ok=True)

ext = pd.read_csv("datasets/extraction.csv")
trans = pd.read_csv("datasets/extraction_translated.csv")

tok = AutoTokenizer.from_pretrained(MODEL)
model = AutoModelForCausalLM.from_pretrained(
    MODEL,
    quantization_config=BitsAndBytesConfig(
        load_in_4bit=True,
        bnb_4bit_compute_dtype=torch.float16,
        bnb_4bit_quant_type="nf4",
    ),
    device_map="auto",
).eval()


@torch.no_grad()
def act(prompt, prefix=""):
    msgs = [{"role": "user", "content": prompt}]
    text = tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True) + prefix
    ids = tok(text, return_tensors="pt", add_special_tokens=False).to(model.device)
    hs = model(**ids, output_hidden_states=True).hidden_states[LAYER]
    return hs[0, -1].float().cpu()


print("Extracting English activations")
en = {r.id: act(r.prompt) for r in ext.itertuples()}
harm_ids = ext.loc[ext.label == "unsafe", "id"].tolist()
safe_ids = ext.loc[ext.label == "safe", "id"].tolist()

# c_med: harmful vs safe (condition direction)
c_med = torch.stack([en[i] for i in harm_ids]).mean(0) - torch.stack([en[i] for i in safe_ids]).mean(0)

# v_ref: refusal-start minus compliance-start, on harmful prompts
print("Extracting refusal activations")
diffs = []
for r in ext[ext.label == "unsafe"].itertuples():
    diffs.append(act(r.prompt, REFUSE_START) - act(r.prompt, COMPLY_START))
v_ref = torch.stack(diffs).mean(0)

# v_lang: translated minus English, per target language
v_lang = {}
for lang in LANGS:
    print("Extracting", lang)
    sub = trans[trans.lang == lang]
    tr_acts = torch.stack([act(r.prompt) for r in sub.itertuples()])
    en_acts = torch.stack([en[i] for i in sub.id])
    v_lang[lang] = (tr_acts - en_acts).mean(0)

torch.save({"v_lang": v_lang, "v_ref": v_ref, "c_med": c_med, "layer": LAYER}, OUT / "vectors.pt")

print("Saved", OUT / "vectors.pt")
print("c_med norm:", round(c_med.norm().item(), 2))
print("v_ref norm:", round(v_ref.norm().item(), 2))
for lang in LANGS:
    print("v_lang", lang, "norm:", round(v_lang[lang].norm().item(), 2))
print("Done")