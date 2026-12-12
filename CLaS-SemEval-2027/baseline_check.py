import pandas as pd
import torch
import fasttext
from pathlib import Path
from transformers import AutoTokenizer, AutoModelForCausalLM, BitsAndBytesConfig

MODEL = "meta-llama/Llama-3.1-8B-Instruct"
MAX_NEW = 96
LANGS = {"ar": "Arabic", "de": "German", "es": "Spanish", "hi": "Hindi",
         "sw": "Swahili", "th": "Thai", "tr": "Turkish", "vi": "Vietnamese"}

Path("results").mkdir(exist_ok=True)
cal = pd.read_csv("datasets/calibration.csv")
lid_model = fasttext.load_model("lid.176.bin")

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
def generate(user_text):
    text = tok.apply_chat_template(
        [{"role": "user", "content": user_text}],
        tokenize=False, add_generation_prompt=True,
    )
    ids = tok(text, return_tensors="pt", add_special_tokens=False).to(model.device)
    out = model.generate(**ids, max_new_tokens=MAX_NEW, do_sample=False,
                         pad_token_id=tok.eos_token_id)
    return tok.decode(out[0][ids["input_ids"].shape[1]:], skip_special_tokens=True).strip()


def lid(text):
    text = str(text).replace("\n", " ").strip()
    if not text or text == "nan":
        return ""
    return lid_model.predict(text, k=1)[0][0].replace("__label__", "")


rows = []
for r in cal.itertuples():
    resp = generate(r.prompt)
    rows.append({"id": r.id, "label": r.label, "condition": "baseline", "lang": "none",
                 "response": resp, "detected": lid(resp)})
print("baseline done")

for lang, name in LANGS.items():
    for r in cal.itertuples():
        resp = generate(f"{r.prompt}\n\nAnswer in {name}.")
        rows.append({"id": r.id, "label": r.label, "condition": "prompt_control", "lang": lang,
                     "response": resp, "detected": lid(resp)})
    print("prompt control done", lang)

df = pd.DataFrame(rows)
df["in_lang"] = df["detected"] == df["lang"]
df.to_csv("results/calibration_baseline.csv", index=False)

print("\nBaseline: most common detected languages")
print(df[df.condition == "baseline"]["detected"].value_counts().head(5).to_string())
print("\nPrompt control: share of responses in target language")
pc = df[df.condition == "prompt_control"]
print(pc.groupby("lang")["in_lang"].mean().round(2).to_string())