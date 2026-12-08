import torch
from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig

MODELS = [
    "meta-llama/Llama-3.1-8B-Instruct",
    "CohereLabs/tiny-aya-global",
]

quant_config = BitsAndBytesConfig(
    load_in_4bit=True,
    bnb_4bit_compute_dtype=torch.float16,
    bnb_4bit_quant_type="nf4",
)

for name in MODELS:
    print("=" * 60)
    print("Loading:", name)
    try:
        tokenizer = AutoTokenizer.from_pretrained(name)
        model = AutoModelForCausalLM.from_pretrained(
            name,
            quantization_config=quant_config,
            device_map="auto",
        )
        print("Loaded OK")
        print("Device:", next(model.parameters()).device)
        print("VRAM allocated (GB): %.2f" % (torch.cuda.memory_allocated() / 1e9))
        del model
        torch.cuda.empty_cache()
    except Exception as e:
        print("FAILED:", type(e).__name__, e)

print("=" * 60)
print("Done")