import json
import torch
from datasets import load_dataset
from transformers import (
    AutoTokenizer,
    AutoModelForCausalLM,
    TrainingArguments,
    Trainer
)
from peft import LoraConfig, get_peft_model


# 强制 MPS 更稳定
torch.backends.cuda.enable_flash_sdp(False)
torch.backends.cuda.enable_mem_efficient_sdp(False)
torch.backends.cuda.enable_math_sdp(True)


# ---------------------
# 1. Dataset loading
# ---------------------
dataset = load_dataset("json", data_files="data/train.jsonl")
dataset = dataset["train"].train_test_split(test_size=0.1)

tokenizer = AutoTokenizer.from_pretrained("./qwen1.5b")
tokenizer.pad_token = tokenizer.eos_token
tokenizer.pad_token_id = tokenizer.eos_token_id


def preprocess(example):
    prompt = f"用户：{example['prompt']}\n助手："
    completion = example["completion"]

    encoded = tokenizer(
        prompt + completion,
        truncation=True,
        max_length=512,
        padding="max_length",
    )

    input_ids = encoded["input_ids"]

    # mask label处理
    prompt_len = len(tokenizer(prompt, add_special_tokens=False)["input_ids"])
    labels = [-100] * prompt_len + input_ids[prompt_len:]

    # pad labels
    labels = labels + [-100] * (512 - len(labels))
    labels = labels[:512]  # 保险

    return {
        "input_ids": input_ids,
        "attention_mask": encoded["attention_mask"],
        "labels": labels
    }



dataset = dataset.map(preprocess)


# ---------------------
# 2. Load model + LoRA
# ---------------------
model = AutoModelForCausalLM.from_pretrained(
    "./qwen1.5b",
    torch_dtype=torch.bfloat16,
    device_map="mps"
)

lora = LoraConfig(
    r=8,
    lora_alpha=16,
    lora_dropout=0.05,
    target_modules=["q_proj", "k_proj", "v_proj", "o_proj",
                    "gate_proj", "up_proj", "down_proj"],
    bias="none",
    task_type="CAUSAL_LM"
)



# ---------------------
# 3. TrainingArguments
# ---------------------
training_args = TrainingArguments(
    output_dir="./output_lora_1.5b",
    num_train_epochs=3,
    per_device_train_batch_size=2,
    gradient_accumulation_steps=8,
    warmup_steps=20,
    learning_rate=2e-5,
    logging_steps=10,
    save_strategy="epoch",
    bf16=True,               # 如报错就改为 fp16=True
    optim="adamw_torch",
    report_to="none",
    fsdp=None,
)


# ---------------------
# 4. Trainer
# ---------------------
trainer = Trainer(
    model=model,
    args=training_args,
    train_dataset=dataset["train"],
    eval_dataset=dataset["test"],
)

trainer.train()

trainer.model.save_pretrained("./output_lora_1.5b")
