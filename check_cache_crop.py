import torch
from transformers import AutoModelForCausalLM, AutoTokenizer, DynamicCache

MODEL_ID = "Qwen/Qwen2.5-0.5B-Instruct"
CACHE_DIR = ".cache/huggingface"


@torch.inference_mode()
def forward_with_cache(model, ids, cache):
    """输入尚未缓存的新 token；mask 覆盖历史和新输入。"""
    total_length = cache.get_seq_length() + ids.shape[1]
    mask = torch.ones(
        (1, total_length),
        dtype=torch.long,
        device=ids.device,
    )

    outputs = model(
        input_ids=ids,
        attention_mask=mask,
        cache=cache,
        use_cache=True,
    )

    # 只保留最后一个位置的预测分数。
    return outputs.logits[:, -1, :].clone()


@torch.inference_mode()
def main():
    if not torch.cuda.is_available():
        raise SystemExit("未检测到 CUDA GPU")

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
    ).eval()

    messages = [
        {"role": "system", "content": "你是一个简洁、友好的助手。"},
        {"role": "user", "content": "请解释什么是机器学习。"},
    ]
    inputs = tokenizer.apply_chat_template(
        messages,
        tokenize=True,
        add_generation_prompt=True,
        return_dict=True,
        return_tensors="pt",
    ).to("cuda")

    prompt_ids = inputs["input_ids"]
    prompt_length = prompt_ids.shape[1]

    # 构造两条不同的分支。按 token 截取，不要求形成完整句子。
    discarded = tokenizer.encode(
        "The weather is sunny today.",
        add_special_tokens=False,
    )[:3]
    replacement = tokenizer.encode(
        "Machine learning uses data.",
        add_special_tokens=False,
    )[:2]

    assert len(discarded) == 3
    assert len(replacement) == 2
    assert discarded[:2] != replacement

    discarded_ids = torch.tensor(
        [discarded], dtype=torch.long, device="cuda"
    )
    replacement_ids = torch.tensor(
        [replacement], dtype=torch.long, device="cuda"
    )

    # A：先处理提示，再进入待丢弃分支。
    cache = DynamicCache(config=model.config)
    forward_with_cache(model, prompt_ids, cache)

    assert cache.get_seq_length() == prompt_length
    print("提示处理后缓存长度:", cache.get_seq_length())

    # 保存所有层的提示 K/V，用于检查 crop 是否保留原内容。
    prefix_snapshots = [
        (layer.keys.clone(), layer.values.clone())
        for layer in cache.layers
    ]

    forward_with_cache(model, discarded_ids, cache)

    assert cache.get_seq_length() == prompt_length + 3
    print("加入待丢弃分支后:", cache.get_seq_length())

    # 关键操作：只保留提示部分。
    # 当前版本使用负数表示删除末尾多少个 token。
    current_length = cache.get_seq_length()
    tokens_to_remove = current_length - prompt_length

    if tokens_to_remove < 0:
        raise ValueError("要保留的长度超过了当前缓存长度")

    if tokens_to_remove > 0:
        cache.crop(-tokens_to_remove)

    assert cache.get_seq_length() == prompt_length
    print("crop 后缓存长度:", cache.get_seq_length())

    # 不仅检查第一层长度，还检查所有层的内容。
    assert len(cache.layers) == len(prefix_snapshots)

    for index, (layer, saved) in enumerate(
        zip(cache.layers, prefix_snapshots)
    ):
        saved_keys, saved_values = saved
        assert torch.equal(layer.keys, saved_keys), (
            f"第 {index} 层的 Key 前缀发生变化"
        )
        assert torch.equal(layer.values, saved_values), (
            f"第 {index} 层的 Value 前缀发生变化"
        )

    print("所有层的提示 K/V 保持不变: True")
    del prefix_snapshots

    # 裁剪后，从保留的提示继续处理替换分支。
    recovered_logits = forward_with_cache(
        model, replacement_ids, cache
    )

    assert cache.get_seq_length() == prompt_length + 2
    print("加入替换分支后:", cache.get_seq_length())

    # B：全新缓存，走相同的“提示 → 替换分支”计算路径。
    fresh_cache = DynamicCache(config=model.config)
    forward_with_cache(model, prompt_ids, fresh_cache)
    fresh_logits = forward_with_cache(
        model, replacement_ids, fresh_cache
    )

    assert fresh_cache.get_seq_length() == prompt_length + 2

    # 检查最终各层缓存，而不只是最后选中的 token。
    for old_layer, fresh_layer in zip(
        cache.layers, fresh_cache.layers
    ):
        torch.testing.assert_close(
            old_layer.keys,
            fresh_layer.keys,
            rtol=1e-4,
            atol=1e-4,
        )
        torch.testing.assert_close(
            old_layer.values,
            fresh_layer.values,
            rtol=1e-4,
            atol=1e-4,
        )

    torch.testing.assert_close(
        recovered_logits,
        fresh_logits,
        rtol=1e-4,
        atol=1e-4,
    )

    max_diff = (
        recovered_logits.float() - fresh_logits.float()
    ).abs().max().item()

    recovered_token = recovered_logits.argmax(dim=-1).item()
    fresh_token = fresh_logits.argmax(dim=-1).item()

    assert recovered_token == fresh_token

    print("裁剪后续算与全新缓存的 K/V 比较: 通过")
    print("最后位置 logits 最大绝对差:", max_diff)
    print("下一 token 编号一致:", recovered_token == fresh_token)
    print("\n全部检查通过：缓存裁剪与继续计算正常。")


if __name__ == "__main__":
    main()