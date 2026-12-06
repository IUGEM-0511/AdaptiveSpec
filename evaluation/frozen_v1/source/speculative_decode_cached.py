import json
import time
from pathlib import Path

import torch
import transformers
from transformers import AutoModelForCausalLM, AutoTokenizer, DynamicCache

import speculative_decode as original


def trim_cache(cache, keep_length):
    """使用负数 crop 参数，删除缓存末尾多余的 token。"""
    current = cache.get_seq_length()

    if not 0 <= keep_length <= current:
        raise ValueError(
            f"非法裁剪：当前长度 {current}，希望保留 {keep_length}"
        )

    remove = current - keep_length
    if remove > 0:
        cache.crop(-remove)

    assert cache.get_seq_length() == keep_length
    return remove


@torch.inference_mode()
def forward_pending(model, full_ids, cache, last_logits_only=False):
    """补算未缓存后缀，可选择只计算最后位置的词表分数。"""
    cached_length = cache.get_seq_length()
    pending = full_ids[:, cached_length:]

    if pending.shape[1] == 0:
        raise ValueError("没有待计算的 token，无法获取新的预测")

    outputs = model(
        input_ids=pending,
        attention_mask=torch.ones_like(full_ids),
        cache=cache,
        use_cache=True,
        logits_to_keep=1 if last_logits_only else 0,
    )

    # 所有新输入都进入缓存，不受 logits 保留数量影响。
    assert cache.get_seq_length() == full_ids.shape[1]

    expected_positions = 1 if last_logits_only else pending.shape[1]
    assert outputs.logits.shape[1] == expected_positions

    predictions = outputs.logits.argmax(dim=-1)
    return predictions, cached_length


@torch.inference_mode()
def speculative_greedy_cached(
    draft,
    target,
    input_ids,
    eos_ids,
    max_new_tokens=32,
    draft_length=4,
    verbose=True,
    profile=False,
    draft_logits_to_keep=1,
    controller=None,
    initial_target_cache=None,
):
    """单条、无 padding 输入的缓存版贪心推测解码。"""
    if input_ids.shape[0] != 1 or input_ids.shape[1] == 0:
        raise ValueError("只支持单条非空输入")

    if max_new_tokens < 0 or draft_length < 1:
        raise ValueError("生成上限不能为负，草稿长度必须至少为 1")

    if profile and input_ids.device.type != "cuda":
        raise ValueError("当前阶段计时仅支持 CUDA 输入")

    if draft_logits_to_keep not in (0, 1):
        raise ValueError('draft_logits_to_keep must be 0 or 1')

    if controller is not None and profile:
        raise ValueError("自适应计时与分阶段 profile 请分开运行")

    ids = input_ids.clone()
    prompt_length = ids.shape[1]

    if initial_target_cache is not None:
        if initial_target_cache.get_seq_length() != prompt_length - 1:
            raise ValueError("接入的目标缓存长度必须等于已确认序列长度减一")
    draft_cache = DynamicCache(config=draft.config)
    # 调用者保证缓存来自同一目标模型和 input_ids 的正确前缀。
    target_cache = (
        DynamicCache(config=target.config)
        if initial_target_cache is None else initial_target_cache
    )
    rounds = []
    target_only = False

    while ids.shape[1] - prompt_length < max_new_tokens:
        prefix_length = ids.shape[1]
        remaining = max_new_tokens - (prefix_length - prompt_length)
        selected_length = draft_length
        if controller is not None:
            selected_length = (
                0 if target_only else controller.choose_draft_length()
            )
            if type(selected_length) is not int or selected_length < 0:
                raise ValueError("控制器必须返回非负整数草稿长度")
            target_only = selected_length == 0
        limit = min(selected_length, remaining)

        assert draft_cache.get_seq_length() < prefix_length
        assert target_cache.get_seq_length() < prefix_length

        draft_cache_start = draft_cache.get_seq_length()
        target_cache_start = target_cache.get_seq_length()

        # 一旦回退，本请求内只调用目标模型，不再补算小模型缓存。
        if target_only:
            predictions, _ = forward_pending(
                target, ids, target_cache, last_logits_only=True
            )
            token = predictions[:, -1:]
            token_id = token.item()
            ids = torch.cat([ids, token], dim=1)
            assert target_cache.get_seq_length() == ids.shape[1] - 1
            rounds.append({
                "round": len(rounds) + 1,
                "mode": "target_only",
                "selected_draft_length": 0,
                "prefix_length": prefix_length,
                "drafted": 0,
                "accepted": 0,
                "emitted": 1,
                "extra_kind": "target_only",
                "draft_cache_start": draft_cache_start,
                "target_cache_start": target_cache_start,
                "draft_removed": 0,
                "target_removed": 0,
                "draft_cache_end": draft_cache.get_seq_length(),
                "target_cache_end": target_cache.get_seq_length(),
                "confirmed_length": ids.shape[1],
                "draft_token_ids": [],
                "emitted_token_ids": [token_id],
            })
            if verbose:
                print(f"第 {len(rounds)} 轮：目标模型续算，输出 1 token")
            if token_id in eos_ids:
                break
            continue

        # 只在启用控制器时计时；固定长度基线保持原有路径。
        if controller is not None:
            if input_ids.device.type == "cuda":
                torch.cuda.synchronize(input_ids.device)
            adaptive_started = time.perf_counter()

        # 阶段一：起草。
        if profile:
            torch.cuda.synchronize(input_ids.device)
            stage_start = time.perf_counter()

        proposed = ids.clone()
        draft_tokens = []

        for _ in range(limit):
            # 两种模式均补算整个后缀，仅改变 logits 的位置范围。
            predictions, _ = forward_pending(
                draft,
                proposed,
                draft_cache,
                last_logits_only=(draft_logits_to_keep == 1),
            )

            token = predictions[:, -1:]
            token_id = token.item()

            draft_tokens.append(token_id)
            proposed = torch.cat([proposed, token], dim=1)

            if token_id in eos_ids:
                break

        k = len(draft_tokens)

        if profile:
            torch.cuda.synchronize(input_ids.device)
            draft_end = time.perf_counter()

        # 阶段二：目标模型保留所有位置，批量验证草稿。
        predictions, processed_start = forward_pending(
            target,
            proposed,
            target_cache,
            last_logits_only=False,
        )

        offset = prefix_length - 1 - processed_start
        assert offset >= 0

        target_tokens = predictions[
            0, offset:offset + k + 1
        ].tolist()
        assert len(target_tokens) == k + 1

        if profile:
            torch.cuda.synchronize(input_ids.device)
            verify_end = time.perf_counter()

        # 阶段三：接受、纠正和缓存回退。
        accepted = 0
        emitted = []
        stopped = False

        for index, token_id in enumerate(draft_tokens):
            if token_id != target_tokens[index]:
                break

            emitted.append(token_id)
            accepted += 1

            if token_id in eos_ids:
                stopped = True
                break

        extra_kind = None

        if not stopped and len(emitted) < remaining:
            extra_token = target_tokens[accepted]
            emitted.append(extra_token)
            extra_kind = "bonus" if accepted == k else "correction"
            stopped = extra_token in eos_ids

        assert 1 <= len(emitted) <= remaining

        addition = torch.tensor(
            [emitted],
            dtype=ids.dtype,
            device=ids.device,
        )
        ids = torch.cat([ids, addition], dim=1)

        # 留下最后一个输出 token，供下一轮补算。
        # 小模型可能还少算一个 token，不能凭空扩展缓存。
        keep_at_most = ids.shape[1] - 1

        draft_keep = min(
            draft_cache.get_seq_length(), keep_at_most
        )
        target_keep = min(
            target_cache.get_seq_length(), keep_at_most
        )

        draft_removed = trim_cache(draft_cache, draft_keep)
        target_removed = trim_cache(target_cache, target_keep)

        assert target_cache.get_seq_length() == keep_at_most
        assert draft_cache.get_seq_length() <= keep_at_most

        record = {
            "round": len(rounds) + 1,
            "prefix_length": prefix_length,
            "drafted": k,
            "accepted": accepted,
            "emitted": len(emitted),
            "extra_kind": extra_kind,
            "draft_cache_start": draft_cache_start,
            "target_cache_start": target_cache_start,
            "draft_removed": draft_removed,
            "target_removed": target_removed,
            "draft_cache_end": draft_cache.get_seq_length(),
            "target_cache_end": target_cache.get_seq_length(),
            "confirmed_length": ids.shape[1],
            "draft_token_ids": draft_tokens,
            "emitted_token_ids": emitted,
        }

        if profile:
            torch.cuda.synchronize(input_ids.device)
            control_end = time.perf_counter()
            record["timing_seconds"] = {
                "draft": draft_end - stage_start,
                "verify": verify_end - draft_end,
                "accept_and_cache": control_end - verify_end,
            }

        rounds.append(record)

        if controller is not None:
            if input_ids.device.type == "cuda":
                torch.cuda.synchronize(input_ids.device)
            elapsed = time.perf_counter() - adaptive_started
            controller.observe(elapsed, len(emitted))
            record["mode"] = "speculative"
            record["selected_draft_length"] = selected_length
            record["adaptive_round_seconds"] = elapsed
            record["controller_after"] = controller.snapshot()

        if verbose:
            print(
                f"第 {record['round']} 轮："
                f"起草 {k}，接受 {accepted}，"
                f"输出 {len(emitted)}，类型 {extra_kind}\n"
                f"  已确认长度={ids.shape[1]}，"
                f"小模型缓存={record['draft_cache_end']}，"
                f"目标缓存={record['target_cache_end']}，"
                f"裁掉={draft_removed}/{target_removed}"
            )

        if stopped:
            break

    return ids, rounds


@torch.inference_mode()
def main():
    if not torch.cuda.is_available():
        raise SystemExit("未检测到 CUDA GPU")

    tokenizer = AutoTokenizer.from_pretrained(
        original.TARGET_ID,
        cache_dir=original.CACHE_DIR,
    )
    draft_tokenizer = AutoTokenizer.from_pretrained(
        original.DRAFT_ID,
        cache_dir=original.CACHE_DIR,
    )

    if tokenizer.get_vocab() != draft_tokenizer.get_vocab():
        raise ValueError("两个模型的 token 编号映射不同")

    def load_model(model_id):
        return AutoModelForCausalLM.from_pretrained(
            model_id,
            dtype=torch.float16,
            device_map="cuda",
            cache_dir=original.CACHE_DIR,
            use_kernels=False,
        ).eval()

    print("加载起草模型……")
    draft = load_model(original.DRAFT_ID)

    print("加载目标模型……")
    target = load_model(original.TARGET_ID)

    eos = target.generation_config.eos_token_id
    if eos is None:
        eos = tokenizer.eos_token_id

    eos_ids = set(eos if isinstance(eos, list) else [eos])
    eos_ids.discard(None)

    prompt = "请用一句话解释什么是机器学习。"
    messages = [
        {"role": "system", "content": "你是一个简洁、友好的助手。"},
        {"role": "user", "content": prompt},
    ]

    inputs = tokenizer.apply_chat_template(
        messages,
        tokenize=True,
        add_generation_prompt=True,
        return_dict=True,
        return_tensors="pt",
    ).to("cuda")

    input_ids = inputs["input_ids"]
    prompt_length = input_ids.shape[1]

    print("\n目标模型独立生成……")
    reference = original.target_greedy(
        target, input_ids, eos_ids
    )

    print("\n无缓存推测解码……")
    uncached, _ = original.speculative_greedy(
        draft, target, input_ids, eos_ids
    )

    print("\n双模型缓存推测解码……")
    cached, rounds = speculative_greedy_cached(
        draft,
        target,
        input_ids,
        eos_ids,
        max_new_tokens=original.MAX_NEW_TOKENS,
        draft_length=original.DRAFT_LENGTH,
    )

    match_target = torch.equal(cached, reference)
    match_uncached = torch.equal(cached, uncached)

    print("\n缓存版回答:")
    print(tokenizer.decode(
        cached[0, prompt_length:],
        skip_special_tokens=True,
    ))
    print("\n与目标模型独立生成一致:", match_target)
    print("与无缓存推测解码一致:", match_uncached)

    report = {
        "draft_model": original.DRAFT_ID,
        "target_model": original.TARGET_ID,
        "torch": torch.__version__,
        "transformers": transformers.__version__,
        "gpu": torch.cuda.get_device_name(0),
        "dtype": "float16",
        "draft_logits_to_keep": 1,
        "target_logits_to_keep": 0,
        "prompt": prompt,
        "max_new_tokens": original.MAX_NEW_TOKENS,
        "draft_length": original.DRAFT_LENGTH,
        "match_target": match_target,
        "match_uncached": match_uncached,
        "reference_tokens": reference[0, prompt_length:].tolist(),
        "uncached_tokens": uncached[0, prompt_length:].tolist(),
        "cached_tokens": cached[0, prompt_length:].tolist(),
        "rounds": rounds,
    }

    path = Path("results/speculative_cached_first_run.json")
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        json.dumps(report, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    print("报告已保存:", path)

    if not (match_target and match_uncached):
        raise AssertionError(
            "发现输出差异，请保留报告并检查首次不同的位置。"
        )


if __name__ == "__main__":
    main()