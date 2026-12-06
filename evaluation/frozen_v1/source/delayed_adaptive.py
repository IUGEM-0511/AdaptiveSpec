import time

import torch

import speculative_decode_cached as cached
from adaptive_policy import AdaptiveDraftController


def synchronize(device):
    if device.type == "cuda":
        torch.cuda.synchronize(device)


@torch.inference_mode()
def delayed_adaptive_greedy(
    draft,
    target,
    input_ids,
    eos_ids,
    max_new_tokens=32,
    calibration_decode_steps=3,
    draft_length=1,
    min_probe_rounds=3,
    window_size=6,
    min_speedup=1.05,
    verbose=False,
    switch_after_tokens=8,
    min_remaining_tokens=8,
):
    """延迟起草；使用切换前最近几个目标解码步骤估计成本。

    返回完整 token 序列和诊断信息。计时必须从本函数调用前开始，
    才能包含请求内校准、起草模型初次提示处理和全部策略开销。
    """
    if input_ids.ndim != 2 or input_ids.shape[0] != 1 or input_ids.shape[1] < 1:
        raise ValueError("仅支持无 padding 的单条非空输入")
    if type(max_new_tokens) is not int or max_new_tokens < 0:
        raise ValueError("输出预算必须为非负整数")
    if type(calibration_decode_steps) is not int or calibration_decode_steps < 1:
        raise ValueError("后续解码校准步数必须至少为 1")
    if type(switch_after_tokens) is not int or switch_after_tokens < calibration_decode_steps + 1:
        raise ValueError("切换位置必须至少包含首 token 和全部成本样本")
    if type(min_remaining_tokens) is not int or min_remaining_tokens < 1:
        raise ValueError("剩余预算门槛必须为正整数")
    # 在生成前验证策略参数。该对象不会用于实际决策。
    AdaptiveDraftController(
        1.0, draft_length=draft_length, min_probe_rounds=min_probe_rounds,
        window_size=window_size, min_speedup=min_speedup, skip_initial_rounds=1,
    )
    prompt_length = input_ids.shape[1]
    info = {
        "switch_after_tokens": switch_after_tokens,
        "min_remaining_tokens": min_remaining_tokens,
        "entry_reason": "not_started",
        "draft_started": False,
        "cost_sample_positions": [],
        "prompt_tokens": prompt_length,
        "max_new_tokens": max_new_tokens,
        "requested_calibration_decode_steps": calibration_decode_steps,
        "calibration_steps": [],
        "calibration_generated_tokens": 0,
        "calibration_decode_seconds_per_token": None,
        "calibration_wall_seconds": 0.0,
        "continuation_started": False,
        "continuation_trace": [],
        "controller_final": None,
        "note": "Calibration emits useful output; its time is part of request latency, not an extra cost to add twice.",
    }
    if max_new_tokens == 0:
        info["stop_reason"] = "length_limit"
        info["entry_reason"] = "zero_budget"
        return input_ids.clone(), info

    device = input_ids.device
    synchronize(device)
    calibration_started = time.perf_counter()
    ids = input_ids.clone()
    target_cache = cached.DynamicCache(config=target.config)
    decode_seconds = []
    stopped = False
    for step in range(min(max_new_tokens, switch_after_tokens)):
        if step == 0:
            started = calibration_started
        else:
            synchronize(device)
            started = time.perf_counter()
        cache_before = target_cache.get_seq_length()
        predictions, _ = cached.forward_pending(
            target, ids, target_cache, last_logits_only=True
        )
        token = predictions[:, -1:]
        token_id = token.item()
        ids = torch.cat([ids, token], dim=1)
        synchronize(device)
        elapsed = time.perf_counter() - started
        assert target_cache.get_seq_length() == ids.shape[1] - 1
        if step > 0:
            decode_seconds.append(elapsed)
        info["calibration_steps"].append({
            "step": step + 1,
            "kind": "prefill_and_first_token" if step == 0 else "decode",
            "seconds": elapsed,
            "token_id": token_id,
            "cache_before": cache_before,
            "cache_after": target_cache.get_seq_length(),
            "confirmed_length": ids.shape[1],
        })
        if token_id in eos_ids:
            stopped = True
            break

    info["calibration_wall_seconds"] = time.perf_counter() - calibration_started
    generated = ids.shape[1] - prompt_length
    info["calibration_generated_tokens"] = generated
    info["calibration_token_ids"] = ids[0, prompt_length:].tolist()
    info["handoff_target_cache_length"] = target_cache.get_seq_length()
    info["handoff_confirmed_length"] = ids.shape[1]
    if decode_seconds:
        samples = decode_seconds[-calibration_decode_steps:]
        info["calibration_decode_seconds_per_token"] = sum(samples) / len(samples)
        info["cost_sample_positions"] = list(range(generated - len(samples) + 1, generated + 1))

    if stopped or generated >= max_new_tokens:
        info["stop_reason"] = "eos" if stopped else "length_limit"
        info["entry_reason"] = "ended_before_entry"
        return ids, info

    remaining = max_new_tokens - generated
    if remaining < min_remaining_tokens:
        # 已知的是最大剩余预算，不是实际剩余回答长度。不创建起草缓存。
        info["entry_reason"] = "insufficient_remaining_budget"
        trace = []
        for _ in range(remaining):
            before = ids.shape[1]
            prediction, _ = cached.forward_pending(target, ids, target_cache, last_logits_only=True)
            token = prediction[:, -1:]
            token_id = token.item()
            ids = torch.cat([ids, token], dim=1)
            assert target_cache.get_seq_length() == ids.shape[1] - 1
            trace.append({
                "mode": "target_only", "prefix_length": before,
                "drafted": 0, "accepted": 0, "emitted": 1,
                "emitted_token_ids": [token_id],
                "target_cache_start": before - 1,
                "target_cache_end": ids.shape[1] - 1,
                "confirmed_length": ids.shape[1],
            })
            if token_id in eos_ids:
                break
        info["continuation_trace"] = trace
        info["continuation_started"] = True
        info["final_target_cache_length"] = target_cache.get_seq_length()
        info["stop_reason"] = "eos" if ids[0, -1].item() in eos_ids else "length_limit"
        return ids, info


    # 剩余预算减去已生成的校准 token；首轮推测仍有小模型提示处理成本。
    info["entry_reason"] = "threshold_reached"
    info["draft_started"] = True
    cost = info["calibration_decode_seconds_per_token"]
    controller = AdaptiveDraftController(
        cost, draft_length=draft_length, min_probe_rounds=min_probe_rounds,
        window_size=window_size, min_speedup=min_speedup, skip_initial_rounds=1,
    )
    remaining = max_new_tokens - generated
    output, trace = cached.speculative_greedy_cached(
        draft, target, ids, eos_ids,
        max_new_tokens=remaining,
        draft_length=draft_length,
        verbose=verbose,
        profile=False,
        draft_logits_to_keep=1,
        controller=controller,
        initial_target_cache=target_cache,
    )
    assert torch.equal(output[:, :ids.shape[1]], ids)
    assert output.shape[1] - prompt_length <= max_new_tokens
    info["continuation_started"] = True
    info["continuation_trace"] = trace
    info["controller_final"] = controller.snapshot()
    info["final_target_cache_length"] = target_cache.get_seq_length()
    info["stop_reason"] = "eos" if output[0, -1].item() in eos_ids else "length_limit"
    return output, info
