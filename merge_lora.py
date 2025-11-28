from peft import PeftModel
from transformers import AutoModelForCausalLM, AutoTokenizer

base = "./qwen1.5b"
lora = "./output_lora_1.5b"
out = "./merged_model_1.5b"

print("🔍 Loading base model...")
model = AutoModelForCausalLM.from_pretrained(
    base,
    trust_remote_code=True,
    torch_dtype="float32"
)

print("🔍 Applying LoRA weights...")
model = PeftModel.from_pretrained(model, lora)
merged_model = model.merge_and_unload()

print("💾 Saving merged model...")
merged_model.save_pretrained(out)

tokenizer = AutoTokenizer.from_pretrained(base, trust_remote_code=True)
tokenizer.save_pretrained(out)

print(f"✔ 模型已合并并保存到：{out}")
