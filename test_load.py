from transformers import AutoModelForCausalLM, AutoTokenizer

model = AutoModelForCausalLM.from_pretrained("./qwen2.5", device_map="auto")
tokenizer = AutoTokenizer.from_pretrained("./qwen2.5", trust_remote_code=True)

print("模型加载成功！")
