import torch
from transformers import AutoModelForCausalLM, AutoTokenizer, DynamicCache

MODEL_ID = "Qwen/Qwen2.5-0.5B-Instruct"
CACHE_DIR = ".cache/huggingface"
MAX_NEW_TOKENS = 64


@torch.inference_mode()
def greedy_decode(model, input_ids, attention_mask, eos_ids, verbose=False):
    """只支持单条输入的教学版贪心解码，不使用 KV 缓存。"""
    ids = input_ids.clone()
    mask = attention_mask.clone()

    for step in range(MAX_NEW_TOKENS):
        outputs = model(
            input_ids=ids,
            attention_mask=mask,
            use_cache=False,
        )

        # logits 形状：[批大小, 输入长度, 词表大小]
        # 最后一个位置的分数，用来预测下一个 token。
        next_token_scores = outputs.logits[:, -1, :]

        # 选择分数最高的 token，形状为 [1, 1]。
        next_token = next_token_scores.argmax(
            dim=-1,
            keepdim=True,
        )

        if verbose and step == 0:
            print("第一次前向计算的 logits 形状:", outputs.logits.shape)
            print("下一个 token 的形状:", next_token.shape)

        # 将新 token 接到序列末尾。
        ids = torch.cat([ids, next_token], dim=1)
        mask = torch.cat(
            [mask, torch.ones_like(next_token)],
            dim=1,
        )

        # 生成结束标记后停止。
        if next_token.item() in eos_ids:
            break

    return ids

@torch.inference_mode()
def greedy_decode_cached(model, input_ids, attention_mask, eos_ids, verbose=False):
    """单条、无 padding 输入的 KV 缓存贪心解码。"""
    ids = input_ids.clone()
    mask = attention_mask.clone()

    # 每次调用都创建独立缓存，避免不同请求混用历史。
    cache = DynamicCache(config=model.config)
    current_input = input_ids

    for step in range(MAX_NEW_TOKENS):
        # 模型会直接更新传入的 cache 对象。
        outputs = model(
            input_ids=current_input,
            attention_mask=mask,
            cache=cache,
            use_cache=True,
        )

        next_token = outputs.logits[:, -1, :].argmax(
            dim=-1,
            keepdim=True,
        )

        if verbose and step < 3:
            print(
                f"缓存版第 {step + 1} 步："
                f"本次输入 {current_input.shape[1]} 个 token，"
                f"缓存长度 {cache.get_seq_length()}，"
                f"mask 长度 {mask.shape[1]}"
            )

        ids = torch.cat([ids, next_token], dim=1)

        if next_token.item() in eos_ids:
            break

        current_input = next_token
        mask = torch.cat(
            [mask, torch.ones_like(next_token)],
            dim=1,
        )

    return ids

def main():
    if not torch.cuda.is_available():
        raise SystemExit("没有检测到 CUDA GPU")

    tokenizer = AutoTokenizer.from_pretrained(
        MODEL_ID,
        cache_dir=CACHE_DIR,
    )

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
        {"role": "user", "content": "请用一句话解释什么是机器学习。"},
    ]

    inputs = tokenizer.apply_chat_template(
        messages,
        tokenize=True,
        add_generation_prompt=True,
        return_dict=True,
        return_tensors="pt",
    ).to("cuda")

    # 模型可能配置一个或多个结束标记。
    eos = model.generation_config.eos_token_id
    if eos is None:
        eos = tokenizer.eos_token_id

    eos_ids = set(eos if isinstance(eos, list) else [eos])
    eos_ids.discard(None)

    print("开始手写贪心生成……")
    manual_ids = greedy_decode(
        model,
        inputs["input_ids"],
        inputs["attention_mask"],
        eos_ids,
    )

    # 单独创建配置，避免模型自带的重复惩罚等设置影响比较。
    # 显式设置完整的对照参数，避免继承模型的重复惩罚。
    print("开始 generate() 对照验证……")
    with torch.inference_mode():
        reference_ids = model.generate(
            **inputs,
            max_new_tokens=MAX_NEW_TOKENS,
            do_sample=False,
            num_beams=1,
            use_cache=False,
            repetition_penalty=1.0,
            no_repeat_ngram_size=0,
            temperature=None,
            top_p=None,
            top_k=None,
            eos_token_id=eos,
            pad_token_id=tokenizer.eos_token_id,
            bos_token_id=tokenizer.bos_token_id,
        )

    prompt_length = inputs["input_ids"].shape[1]

    print("\n手写循环的回答:")
    print(tokenizer.decode(
        manual_ids[0, prompt_length:],
        skip_special_tokens=True,
    ))

    print("\ngenerate() 的回答:")
    print(tokenizer.decode(
        reference_ids[0, prompt_length:],
        skip_special_tokens=True,
    ))

    matched = torch.equal(manual_ids, reference_ids)
    print("\nToken 编号是否完全一致:", matched)

    if not matched:
        raise AssertionError("两种实现输出不同，需要检查差异。")
    print("\n开始 KV 缓存版生成……")
    cached_ids = greedy_decode_cached(
        model,
        inputs["input_ids"],
        inputs["attention_mask"],
        eos_ids,
    )

    print("\nKV 缓存版回答:")
    print(tokenizer.decode(
        cached_ids[0, prompt_length:],
        skip_special_tokens=True,
    ))

    cache_matched = torch.equal(manual_ids, cached_ids)
    print("\n缓存版与无缓存版 token 是否完全一致:", cache_matched)

    if not cache_matched:
        # 找到首次不同的位置，方便后续定位。
        common_length = min(
            manual_ids.shape[1],
            cached_ids.shape[1],
        )
        differences = (
            manual_ids[0, :common_length]
            != cached_ids[0, :common_length]
        ).nonzero(as_tuple=True)[0]

        if differences.numel() > 0:
            position = differences[0].item()
            print("首次不同的新 token 序号:", position - prompt_length + 1)
            print("无缓存 token ID:", manual_ids[0, position].item())
            print("有缓存 token ID:", cached_ids[0, position].item())
        else:
            print("公共部分一致，但序列长度不同。")

        raise AssertionError("缓存版与无缓存版输出不同，需要进一步检查。")


if __name__ == "__main__":
    main()