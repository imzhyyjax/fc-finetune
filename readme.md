## 📘 fc-finetune — LoRA Fine-Tuning Qwen on MPS (Mac)

本项目演示如何在 Mac M3 / Apple Silicon（MPS） 上使用 LoRA 微调 Qwen 模型，实现：

🧩 结构化信息抽取（NER / JSON 输出）

🤖 在 Ollama 中运行 LoRA 微调后的 Qwen 模型

🔄 合并 LoRA → HF 模型 → GGUF

💻 轻量级本地 Function-Calling 示例

整个流程无需大显卡，是非常适合个人尝试的 LoRA 微调流水线。

## 🌟 Features

支持 Qwen 0.5B / 1.5B 小模型

基于 HuggingFace Transformers + PEFT + LoRA

可以生成结构化 JSON

支持合并 LoRA 并转换为 GGUF

可在 Ollama 完全本地运行

## 📁 项目结构
```
fc_finetune/
│
├── train.py                 # LoRA 微调（简化版）
├── train_1.5b.py            # 针对 Qwen-1.5B 的版本
├── merge_lora.py            # 合并 LoRA 与基础模型
├── convert_hf_to_gguf.py    # llama.cpp GGUF 转换脚本
│
├── data/
│   └── train.jsonl          # 微调训练数据（自然语言 → JSON）
│
├── output_lora/             # LoRA 权重输出
├── merged_model/            # 合并后的 HF 模型
├── qwen-1.5b-fc.gguf        # 最终可放进 Ollama 的模型
│
└── Modelfile                # Ollama 模型定义
```

## 🔄 转换为 GGUF（用于 Ollama）
```
python3 ~/llama.cpp/convert_hf_to_gguf.py \
  --outfile qwen-1.5b-fc.gguf \
  --outtype q8_0 \
  merged_model_1.5b
```
