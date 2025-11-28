import ollama
import json

prompt = "周杰伦下周五在上海开演唱会"

res = ollama.chat(
    model="qwen-fc",
    messages=[{"role": "user", "content": prompt}]
)

print("模型输出：", res["message"]["content"])
