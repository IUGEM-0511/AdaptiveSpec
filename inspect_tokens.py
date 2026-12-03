from transformers import AutoTokenizer

MODEL_ID = "Qwen/Qwen2.5-0.5B-Instruct"

tokenizer = AutoTokenizer.from_pretrained(
    MODEL_ID,
    cache_dir=".cache/huggingface",
)

# 第一部分：普通文字如何变成 token 编号。
text = "你好，我正在学习机器学习。"

token_ids = tokenizer.encode(text, add_special_tokens=False)

print("原始文字:", text)
print("Token 编号:", token_ids)
print("Token 数量:", len(token_ids))
print("解码还原:", tokenizer.decode(token_ids))

# 第二部分：聊天消息如何被组织成模型输入。
messages = [
    {"role": "system", "content": "你是一个简洁、友好的中文助手。"},
    {"role": "user", "content": text},
]

formatted_text = tokenizer.apply_chat_template(
    messages,
    tokenize=False,
    add_generation_prompt=True,
)

print("\n聊天模板处理后的文字:")
print(formatted_text)

inputs = tokenizer.apply_chat_template(
    messages,
    tokenize=True,
    add_generation_prompt=True,
    return_dict=True,
    return_tensors="pt",
)

print("输入张量的形状:", inputs["input_ids"].shape)
print("加入聊天模板后的 token 数:", inputs["input_ids"].shape[1])