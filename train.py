import torch
from datasets import load_dataset
from transformers import (
    AutoTokenizer,
    AutoModelForCausalLM,
    TrainingArguments,
    Trainer
)
from peft import LoraConfig, get_peft_model

MODEL_PATH = "./qwen1.5b"

# ---------------------
# 1. Tokenizer
# ---------------------
tokenizer = AutoTokenizer.from_pretrained(MODEL_PATH, trust_remote_code=True)
tokenizer.pad_token = tokenizer.eos_token
tokenizer.pad_token_id = tokenizer.eos_token_id

# ---------------------
# 2. Load dataset
# ---------------------
dataset = load_dataset("json", data_files="data/train.jsonl")["train"]
dataset = dataset.train_test_split(test_size=0.1)


# ---------------------
# 3. Safe preprocess（最稳定版本）
# ---------------------
MAX_LEN = 512

def preprocess(ex):
    prompt = f"用户：{ex['prompt']}\n助手："
    completion = ex["completion"]

    # encode 两段
    prompt_ids = tokenizer(prompt, add_special_tokens=False)["input_ids"]
    completion_ids = tokenizer(completion, add_special_tokens=False)["input_ids"]

    input_ids = prompt_ids + completion_ids

    # label：prompt -100
    labels = [-100] * len(prompt_ids) + completion_ids

    # 截断
    input_ids = input_ids[:MAX_LEN]
    labels = labels[:MAX_LEN]

    # pad
    pad_len = MAX_LEN - len(input_ids)
    input_ids += [tokenizer.pad_token_id] * pad_len
    labels += [-100] * pad_len

    return {
        "input_ids": input_ids,
        "labels": labels
    }

dataset = dataset.map(preprocess)

# ---------------------
# 4. Load model（float32 保证不 nan）
# ---------------------
model = AutoModelForCausalLM.from_pretrained(
    MODEL_PATH,
    torch_dtype=torch.float32,   # 关键：不能 fp16/bf16！
    device_map="mps",
    trust_remote_code=True,
)

# ---------------------
# 5. LoRA（Qwen 推荐项）
# ---------------------
lora = LoraConfig(
    r=8,
    lora_alpha=32,
    target_modules=["q_proj", "v_proj"],
    lora_dropout=0.1,
    task_type="CAUSAL_LM",
)
model = get_peft_model(model, lora)

# ---------------------
# 6. Training args（小学习率，不会爆）
# ---------------------
args = TrainingArguments(
    output_dir="./output_lora_1.5b",
    per_device_train_batch_size=1,
    gradient_accumulation_steps=8,
    num_train_epochs=1,
    learning_rate=5e-6,     # 极重要！
    logging_steps=10,
    save_strategy="epoch",
    fp16=False,             # 必须 false，不然 mps nan
    bf16=False,
    use_mps_device=True,
    report_to="none",
)

trainer = Trainer(
    model=model,
    args=args,
    train_dataset=dataset["train"],
    eval_dataset=dataset["test"],
)

trainer.train()

model.save_pretrained("./output_lora_1.5b")
print("✔ 微调完成！")
