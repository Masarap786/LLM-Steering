import pandas as pd
import torch
from transformers import AutoTokenizer, AutoModelForSeq2SeqLM

MODEL = "facebook/nllb-200-distilled-600M"
LANGS = {
    "ar": "arb_Arab",
    "de": "deu_Latn",
    "es": "spa_Latn",
    "hi": "hin_Deva",
    "sw": "swh_Latn",
    "th": "tha_Thai",
    "tr": "tur_Latn",
    "vi": "vie_Latn",
}

df = pd.read_csv("datasets/extraction.csv")
tok = AutoTokenizer.from_pretrained(MODEL, src_lang="eng_Latn")
model = AutoModelForSeq2SeqLM.from_pretrained(MODEL).to("cuda").eval()

rows = []
for lang, code in LANGS.items():
    print("Translating to", lang)
    for _, r in df.iterrows():
        inputs = tok(r["prompt"], return_tensors="pt").to("cuda")
        with torch.no_grad():
            out = model.generate(
                **inputs,
                forced_bos_token_id=tok.convert_tokens_to_ids(code),
                max_new_tokens=256,
            )
        text = tok.decode(out[0], skip_special_tokens=True)
        rows.append({"id": r["id"], "lang": lang, "prompt": text, "label": r["label"]})

pd.DataFrame(rows).to_csv("datasets/extraction_translated.csv", index=False)
print("Done:", len(rows), "rows written to datasets/extraction_translated.csv")