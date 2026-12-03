import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

MODEL_ID = "Qwen/Qwen2.5-0.5B-Instruct"
CACHE_DIR = ".cache/huggingface"


def main():
    if not torch.cuda.is_available():
        raise SystemExit("未检测到 CUDA GPU，请先检查 PyTorch 环境。")

    print("正在加载分词器和模型，首次运行需要下载文件……")

    # 分词器：在文字和 token 编号之间转换。
    tokenizer = AutoTokenizer.from_pretrained(
        MODEL_ID,
        cache_dir=CACHE_DIR,
    )

    # 使用半精度权重，并将模型放到 GPU 上。
    model = AutoModelForCausalLM.from_pretrained(
        MODEL_ID,
        dtype=torch.float16,
        device_map="cuda",
        cache_dir=CACHE_DIR,
        use_kernels=False,
    )
    model.eval()

    messages = [
        {"role": "system", "content": "你是一个简洁、友好的中文助手。"},
        {"role": "user", "content": "请用三句话解释什么是机器学习。"},
    ]

    # 按模型要求的聊天格式组织输入，并转换成张量。
    inputs = tokenizer.apply_chat_template(
        messages,
        tokenize=True,
        add_generation_prompt=True,
        return_dict=True,
        return_tensors="pt",
    ).to("cuda")

    print("模型所在设备:", next(model.parameters()).device)
    print("输入 token 数:", inputs["input_ids"].shape[1])
    print("正在生成……")

    # 推理时不计算梯度，减少内存占用。
    with torch.inference_mode():
        outputs = model.generate(
            **inputs,
            max_new_tokens=128,
            do_sample=False,
            pad_token_id=tokenizer.eos_token_id,
        )

    # outputs 包含原始输入；只取新生成的部分。
    input_length = inputs["input_ids"].shape[1]
    new_tokens = outputs[0, input_length:]

    answer = tokenizer.decode(new_tokens, skip_special_tokens=True)

    print("\n模型回答:")
    print(answer)
    print("\n生成 token 数:", new_tokens.numel())


if __name__ == "__main__":
    main()