#!/bin/bash

python3 convert_hf_to_gguf.py \
    --model ./merged_model_1.5b \
    --outfile qwen-1.5b-fc.gguf \
    --outtype q4_k_m

echo "✔ GGUF 转换完成：qwen-1.5b-fc.gguf"
