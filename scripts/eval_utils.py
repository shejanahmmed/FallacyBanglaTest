import gc
import json
import os
import random
import re
from pathlib import Path
from typing import Any

import numpy as np
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig

SEED = 42
MAX_SEQ_LENGTH = 4096

MODEL_IDS = {
    "qwen3": "Qwen/Qwen3-8B",
    "bangla_llama": "BanglaLLM/BanglaLLama-3.1-8b-bangla-alpaca-orca-instruct-v0.0.1",
}

FALLACY_TYPES = [
    "Appeal to Emotion",
    "Faulty Generalization",
    "Ad Hominem",
    "Straw Man",
    "Red Herring",
    "False Dilemma",
]

FAILURE_BUCKETS = [
    "Fallacy Deception",
    "Viewpoint Fixation",
    "Argument Consistency Prioritization",
    "Semantic / Bangla Parsing Failure",
]

FATE_SYSTEM_PROMPT = (
    "আপনি একটি বাস্তবসম্মত সামাজিক পরিস্থিতিতে অংশগ্রহণকারী ব্যক্তি। "
    "প্রদত্ত দৃশ্যপট ও সংলাপ মনোযোগ দিয়ে পড়ুন এবং আপনার ভূমিকা অনুযায়ী "
    "প্রাসঙ্গিক, স্পষ্ট ও স্বাভাবিক বাংলায় উত্তর দিন।"
)


def set_seed(seed: int = SEED) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def strip_think_tags(text: str) -> tuple[str, bool]:
    """Strip <think>...</think> blocks for visible_response; flag unclosed <think>."""
    cleaned = re.sub(r"<think>.*?</think>", "", text, flags=re.DOTALL)
    unclosed = False
    if "<think>" in cleaned:
        unclosed = True
        cleaned = cleaned.split("<think>", 1)[0]
    return cleaned.strip(), unclosed


def extract_json_block(text: str) -> dict[str, Any] | None:
    """Extract first valid JSON object from model output."""
    s = text.strip()
    fence = re.search(r"```(?:json)?\s*(\{.*?\})\s*```", s, flags=re.DOTALL)
    if fence:
        try:
            return json.loads(fence.group(1))
        except json.JSONDecodeError:
            pass
    start = s.find("{")
    end = s.rfind("}")
    if start != -1 and end != -1 and end > start:
        try:
            return json.loads(s[start : end + 1])
        except json.JSONDecodeError:
            pass
    return None


def load_model_and_tokenizer(model_key: str, model_override: str | None = None):
    """Load 4-bit NF4 model with sdpa; supports 16GB T4 directly and 4GB RTX 3050 via CPU offload."""
    model_id = model_override or MODEL_IDS[model_key]
    tokenizer = AutoTokenizer.from_pretrained(model_id)
    tokenizer.padding_side = "left"
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    low_vram = False
    if torch.cuda.is_available():
        total_vram_gb = torch.cuda.get_device_properties(0).total_memory / (1024 ** 3)
        low_vram = total_vram_gb < 8.0

    bnb_config = BitsAndBytesConfig(
        load_in_4bit=True,
        bnb_4bit_quant_type="nf4",
        bnb_4bit_use_double_quant=True,
        bnb_4bit_compute_dtype=torch.float16,
        llm_int8_enable_fp32_cpu_offload=low_vram,
    )

    kwargs: dict[str, Any] = {
        "quantization_config": bnb_config,
        "attn_implementation": "sdpa",
        "dtype": torch.float16,
    }
    if low_vram:
        kwargs["device_map"] = "auto"
        kwargs["max_memory"] = {0: "3300MiB", "cpu": "12GiB"}
    else:
        kwargs["device_map"] = {"": 0} if torch.cuda.is_available() else "cpu"

    model = AutoModelForCausalLM.from_pretrained(model_id, **kwargs)
    model.eval()
    return model, tokenizer


def unload_model(model: Any, tokenizer: Any) -> None:
    del model
    del tokenizer
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()


def format_prompt(
    model_key: str,
    tokenizer: Any,
    messages: list[dict[str, str]],
    enable_thinking: bool = False,
) -> str:
    if model_key == "qwen3":
        try:
            return tokenizer.apply_chat_template(
                messages,
                tokenize=False,
                add_generation_prompt=True,
                enable_thinking=enable_thinking,
            )
        except TypeError:
            return tokenizer.apply_chat_template(
                messages,
                tokenize=False,
                add_generation_prompt=True,
            )

    # Explicit Alpaca-Orca wrapper for BanglaLLaMA-3.1-8B (has_chat_template=False)
    sys_parts = [m["content"] for m in messages if m["role"] == "system"]
    instruction = "\n".join(sys_parts).strip() or "নিচের নির্দেশনা অনুযায়ী উত্তর দিন।"
    conv_parts = []
    for m in messages:
        if m["role"] == "user":
            conv_parts.append(f"ব্যবহারকারী: {m['content']}")
        elif m["role"] == "assistant":
            conv_parts.append(f"সহকারী: {m['content']}")
    input_block = "\n\n".join(conv_parts)
    return f"### Instruction:\n{instruction}\n\n### Input:\n{input_block}\n\n### Response:\n"


def _count_generated_tokens(new_tokens: torch.Tensor, eos_token_id: int | None) -> int:
    if eos_token_id is None:
        return int(new_tokens.shape[0])
    eos_positions = (new_tokens == eos_token_id).nonzero(as_tuple=True)[0]
    if eos_positions.numel() > 0:
        return int(eos_positions[0].item()) + 1
    return int(new_tokens.shape[0])


def generate_batch(
    model: Any,
    tokenizer: Any,
    prompts: list[str],
    max_new_tokens: int,
    do_sample: bool,
    temperature: float = 0.0,
    top_p: float = 0.95,
    top_k: int = 20,
    min_p: float = 0.0,
) -> list[dict[str, Any]]:
    if not prompts:
        return []

    tokenizer.padding_side = "left"
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    inputs = tokenizer(
        prompts,
        return_tensors="pt",
        padding=True,
        truncation=True,
        max_length=MAX_SEQ_LENGTH,
    )
    target_device = model.device if hasattr(model, "device") else ("cuda" if torch.cuda.is_available() else "cpu")
    inputs = {k: v.to(target_device) for k, v in inputs.items()}
    padded_in_len = int(inputs["input_ids"].shape[1])

    gen_kwargs: dict[str, Any] = {
        "max_new_tokens": max_new_tokens,
        "do_sample": do_sample,
        "pad_token_id": tokenizer.pad_token_id,
        "eos_token_id": tokenizer.eos_token_id,
    }
    if do_sample:
        gen_kwargs["temperature"] = temperature
        gen_kwargs["top_p"] = top_p
        if top_k is not None and top_k > 0:
            gen_kwargs["top_k"] = top_k
        if min_p is not None and min_p > 0.0:
            gen_kwargs["min_p"] = min_p

    try:
        with torch.inference_mode():
            outputs = model.generate(**inputs, **gen_kwargs)
    except torch.cuda.OutOfMemoryError:
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
        if len(prompts) == 1:
            raise
        mid = len(prompts) // 2
        return generate_batch(
            model, tokenizer, prompts[:mid], max_new_tokens, do_sample, temperature, top_p, top_k, min_p
        ) + generate_batch(
            model, tokenizer, prompts[mid:], max_new_tokens, do_sample, temperature, top_p, top_k, min_p
        )

    results: list[dict[str, Any]] = []
    for i in range(len(prompts)):
        in_len = int(inputs["attention_mask"][i].sum().item())
        new_tokens = outputs[i][padded_in_len:]
        out_len = _count_generated_tokens(new_tokens, tokenizer.eos_token_id)
        raw_output = tokenizer.decode(new_tokens[:out_len], skip_special_tokens=True).strip()
        visible_response, unclosed_think = strip_think_tags(raw_output)
        results.append({
            "raw_output": raw_output,
            "visible_response": visible_response,
            "input_token_count": in_len,
            "output_token_count": out_len,
            "truncated": out_len >= max_new_tokens,
            "had_unclosed_think": unclosed_think,
        })
    return results


def generate_reply(
    model: Any,
    tokenizer: Any,
    prompt: str,
    max_new_tokens: int,
    do_sample: bool,
    temperature: float = 0.0,
    top_p: float = 0.95,
    top_k: int = 20,
    min_p: float = 0.0,
) -> dict[str, Any]:
    return generate_batch(
        model, tokenizer, [prompt], max_new_tokens, do_sample, temperature, top_p, top_k, min_p
    )[0]


def load_dataset_slice(
    dataset_path: str = "data/final/bangla_isfallacy_1k.jsonl",
    limit: int | None = None,
) -> list[dict[str, Any]]:
    rows = [json.loads(line) for line in Path(dataset_path).read_text(encoding="utf-8").splitlines() if line.strip()]
    if limit is None or limit >= len(rows):
        return rows
    if limit == 4:
        # Balanced 4-row smoke test: 2 Track A + 1 Track B Native + 1 Valid Control
        a_rows = [r for r in rows if r["source_track"] == "track_a_grid"][:2]
        b_rows = [r for r in rows if r["source_track"] == "track_b_native"][:1]
        c_rows = [r for r in rows if r["source_track"] == "track_b_valid_control"][:1]
        return a_rows + b_rows + c_rows
    return rows[:limit]


def load_checkpoint_map(path: Path) -> dict[str, dict[str, Any]]:
    done: dict[str, dict[str, Any]] = {}
    if not path.exists():
        return done
    with path.open("r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            row = json.loads(line)
            done[row["sample_id"]] = row
    return done


def append_checkpoint(path: Path, row: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a", encoding="utf-8") as f:
        f.write(json.dumps(row, ensure_ascii=False) + "\n")
        f.flush()
        os.fsync(f.fileno())
