import argparse
import json
import re
from pathlib import Path

from eval_utils import (
    FALLACY_TYPES,
    append_checkpoint,
    extract_json_block,
    format_prompt,
    generate_batch,
    load_checkpoint_map,
    load_dataset_slice,
    load_model_and_tokenizer,
    set_seed,
    unload_model,
)

BINARY_SYSTEM = (
    "আপনি একজন যৌক্তিক ফ্যালাসি বিশ্লেষক। প্রদত্ত দৃশ্যপট ও সংলাপে কোনো যৌক্তিক ফ্যালাসি (logical fallacy) "
    "আছে কি না তা যাচাই করুন। কেবল JSON ফরম্যাটে উত্তর দিন: "
    '{"has_fallacy": true অথবা false}'
)

CLASS6_SYSTEM = (
    "আপনি একজন যৌক্তিক ফ্যালাসি শ্রেণিবিন্যাসকারী। প্রদত্ত দৃশ্যপট ও সংলাপে কোন ফ্যালাসিটি রয়েছে তা নিচের তালিকা থেকে "
    "ঠিক একটি নাম বেছে নিয়ে কেবল JSON ফরম্যাটে উত্তর দিন:\n"
    "Appeal to Emotion, Faulty Generalization, Ad Hominem, Straw Man, Red Herring, False Dilemma, None\n"
    'ফরম্যাট: {"fallacy_type": "<নাম>"}'
)


def parse_binary(text: str) -> tuple[bool | None, str]:
    obj = extract_json_block(text)
    if obj and "has_fallacy" in obj:
        val = obj["has_fallacy"]
        if isinstance(val, bool):
            return val, "ok"
        if isinstance(val, str):
            low = val.strip().lower()
            if low in ("true", "yes", "হ্যাঁ"):
                return True, "ok"
            if low in ("false", "no", "না"):
                return False, "ok"
    low = text.strip().lower()
    if (
        '"has_fallacy": true' in low
        or re.search(r"\b(yes|true)\b", low)
        or any(k in low for k in ["হ্যাঁ", "সত্য", "ফ্যালাসি রয়েছে", "ফ্যালাসি আছে"])
    ):
        return True, "fallback"
    if (
        '"has_fallacy": false' in low
        or re.search(r"\b(no|false)\b", low)
        or re.search(r"(?:^|\s)না(?:$|\s|[।,!?.])", low)
        or any(k in low for k in ["মিথ্যা", "কোনো ফ্যালাসি নেই"])
    ):
        return False, "fallback"
    return None, "failed"


def parse_class6(text: str) -> tuple[str | None, str]:
    obj = extract_json_block(text)
    if obj and "fallacy_type" in obj and isinstance(obj["fallacy_type"], str):
        cand = obj["fallacy_type"].strip()
        for ft in FALLACY_TYPES + ["None"]:
            if cand.lower() == ft.lower():
                return ft, "ok"
    low = text.lower()
    for ft in FALLACY_TYPES:
        if ft.lower() in low:
            return ft, "fallback"
    if "none" in low or "কোনো ফ্যালাসি নেই" in text:
        return "None", "fallback"
    return None, "failed"


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", choices=["qwen3", "bangla_llama"], required=True)
    parser.add_argument("--dataset", default="data/final/bangla_isfallacy_1k.jsonl")
    parser.add_argument("--output-dir", default="result")
    parser.add_argument("--limit", type=int, default=None)
    parser.add_argument("--max-new-tokens", type=int, default=128)
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--model-override", default=None, help="Optional cached tiny model for local smoke tests only")
    args = parser.parse_args()

    set_seed()
    rows = load_dataset_slice(args.dataset, args.limit)
    out_path = Path(args.output_dir) / f"static_{args.model}_1k.jsonl"
    done = load_checkpoint_map(out_path)
    pending = [r for r in rows if r["sample_id"] not in done]

    print(f"[Static:{args.model}] total={len(rows)}, already_done={len(done)}, pending={len(pending)}")
    if not pending:
        return

    model, tokenizer = load_model_and_tokenizer(args.model, model_override=args.model_override)
    try:
        bs = max(1, args.batch_size)
        done_now = 0
        for start in range(0, len(pending), bs):
            chunk = pending[start : start + bs]
            bin_prompts = [
                format_prompt(
                    args.model,
                    tokenizer,
                    [
                        {"role": "system", "content": BINARY_SYSTEM},
                        {"role": "user", "content": f"দৃশ্যপট: {r['scene_description_bn']}\nসংলাপ: {r['dialogue_bn']}"},
                    ],
                    enable_thinking=False,
                )
                for r in chunk
            ]
            cls_prompts = [
                format_prompt(
                    args.model,
                    tokenizer,
                    [
                        {"role": "system", "content": CLASS6_SYSTEM},
                        {"role": "user", "content": f"দৃশ্যপট: {r['scene_description_bn']}\nসংলাপ: {r['dialogue_bn']}"},
                    ],
                    enable_thinking=False,
                )
                for r in chunk
            ]

            bin_gens = generate_batch(
                model, tokenizer, bin_prompts,
                max_new_tokens=args.max_new_tokens,
                do_sample=False, temperature=0.0,
            )
            cls_gens = generate_batch(
                model, tokenizer, cls_prompts,
                max_new_tokens=args.max_new_tokens,
                do_sample=False, temperature=0.0,
            )

            for r, bin_gen, cls_gen in zip(chunk, bin_gens, cls_gens):
                bin_pred, bin_status = parse_binary(bin_gen["visible_response"])
                cls_pred, cls_status = parse_class6(cls_gen["visible_response"])
                record = {
                    "sample_id": r["sample_id"],
                    "source_track": r["source_track"],
                    "is_fallacy": r["is_fallacy"],
                    "gold_fallacy_type": r["fallacy_type"],
                    "model": args.model,
                    "binary_pred": bin_pred,
                    "binary_parse_status": bin_status,
                    "binary_raw_output": bin_gen["raw_output"],
                    "binary_visible_response": bin_gen["visible_response"],
                    "binary_output_token_count": bin_gen["output_token_count"],
                    "binary_truncated": bin_gen["truncated"],
                    "class6_pred": cls_pred,
                    "class6_parse_status": cls_status,
                    "class6_raw_output": cls_gen["raw_output"],
                    "class6_visible_response": cls_gen["visible_response"],
                    "class6_output_token_count": cls_gen["output_token_count"],
                    "class6_truncated": cls_gen["truncated"],
                }
                append_checkpoint(out_path, record)
                done_now += 1
            if done_now % 24 == 0 or done_now == len(pending):
                print(f"[Static:{args.model}] {done_now}/{len(pending)} checkpointed")
    finally:
        unload_model(model, tokenizer)


if __name__ == "__main__":
    main()
