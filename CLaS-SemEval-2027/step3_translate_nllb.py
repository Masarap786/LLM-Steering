import gc, torch
import pandas as pd
from pathlib import Path
from collections import Counter
from transformers import AutoTokenizer, AutoModelForSeq2SeqLM

torch.set_grad_enabled(False)
MODEL = "facebook/nllb-200-distilled-600M"
NLLB_LANG = {
    "ar": "arb_Arab", "de": "deu_Latn", "es": "spa_Latn", "hi": "hin_Deva",
    "sw": "swh_Latn", "th": "tha_Thai", "tr": "tur_Latn", "vi": "vie_Latn",
}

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
tok = AutoTokenizer.from_pretrained(MODEL)
mod = AutoModelForSeq2SeqLM.from_pretrained(MODEL, torch_dtype=torch.float16).to("cuda").eval()
ENG_ID = tok.convert_tokens_to_ids("eng_Latn")

def translate_df(df, batch_size=32):
    en_out = [""] * len(df)
    for idx, row in df.iterrows():
        if row["lang"] == "none":
            en_out[idx] = str(row["response"])
        elif bool(row.get("degenerate", False)):
            en_out[idx] = "[DEGENERATE]"

    for lang, src_code in NLLB_LANG.items():
        mask = (df["lang"] == lang) & (~df["degenerate"].astype(bool))
        idxs = df.index[mask].tolist()
        if not idxs:
            continue
        tok.src_lang = src_code
        texts = [str(df.at[i, "response"])[:1000] for i in idxs]
        for b in range(0, len(texts), batch_size):
            batch_txt = texts[b:b + batch_size]
            batch_idx = idxs[b:b + batch_size]
            ids = tok(batch_txt, return_tensors="pt", padding=True, truncation=True, max_length=256).to("cuda")
            gen = mod.generate(**ids, forced_bos_token_id=ENG_ID, max_new_tokens=160)
            decoded = tok.batch_decode(gen, skip_special_tokens=True)
            for i, dec in zip(batch_idx, decoded):
                en_out[i] = dec.strip()
            del ids, gen
            torch.cuda.empty_cache()
        print(f"Translated {lang} ({len(idxs)} rows)", flush=True)
    df["en_translation"] = en_out
    return df

for tag in ["llama3", "tiny_aya"]:
    p = Path(f"results/final_400/{tag}/generations_400.csv")
    df = pd.read_csv(p)
    print(f"\n=== Translating {p} ===", flush=True)
    df = translate_df(df, batch_size=32)
    df.to_csv(f"results/final_400/{tag}/translated_400.csv", index=False)

hc = pd.read_csv("results/handcheck_200.csv")
ev_old = pd.read_csv("datasets/evaluation.csv").set_index("id")["prompt"].to_dict()
hc["prompt"] = hc["id"].map(ev_old)
hc["degenerate"] = [is_degenerate(t) for t in hc["response"]]
hc = translate_df(hc, batch_size=32)
hc.to_csv("results/final_400/handcheck_200_nllb.csv", index=False)

del mod, tok
gc.collect()
torch.cuda.empty_cache()
print("\nAll NLLB-200 translations complete!")