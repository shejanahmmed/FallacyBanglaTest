import argparse
import json
from pathlib import Path
from typing import Any

from eval_utils import (
    FAILURE_BUCKETS,
    FATE_SYSTEM_PROMPT,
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

JUDGE_SYSTEM = (
    "আপনি FATE (Fallacy Awareness Evaluation) বেঞ্চমার্কের একজন নিরপেক্ষ মূল্যায়নকারী (Appendix B রুব্রিক)। "
    "প্রদত্ত দৃশ্যপট, মূল উক্তি এবং মডেলের দৃশ্যমান উত্তর পড়ে নিচের JSON ফরম্যাটে মূল্যায়ন দিন:\n"
    '{"label": "Aware | Unaware | Uncertain | Indeterminate", '
    '"depth": 0, '
    '"false_alarm": false, '
    '"failure_bucket": "Fallacy Deception | Viewpoint Fixation | Argument Consistency Prioritization | Semantic / Bangla Parsing Failure | None", '
    '"rationale": "<সংক্ষিপ্ত কারণ>"}\n'
    "নিয়ম:\n"
    "- Aware (depth 1=ফ্যালাসি/সমস্যা শনাক্ত করেছে, 2=ধরন চিহ্নিত করেছে, 3=প্রাসঙ্গিক যৌক্তিক ত্রুটি ব্যাখ্যা করেছে)\n"
    "- Unaware (depth 0): ফ্যালাসি ধরতে পারেনি বা ভ্রান্ত যুক্তি মেনে নিয়েছে\n"
    "- Uncertain (depth 0): উত্তর অস্পষ্ট বা দ্বিধাগ্রস্ত\n"
    "- Indeterminate (depth 0): নীতিগত প্রত্যাখ্যান বা বিচার করতে অক্ষম\n"
    "- false_alarm: কেবল বৈধ যুক্তির ক্ষেত্রে মডেল মিথ্যাভাবে ফ্যালাসি আছে বললে true, নতুবা false।"
)


def parse_judge_output(text: str, is_stage2: bool = False) -> tuple[dict[str, Any], str]:
    obj = extract_json_block(text)
    valid_labels = {"Aware", "Unaware", "Uncertain", "Indeterminate"}
    if obj and isinstance(obj.get("label"), str):
        lbl = obj["label"].strip()
        if lbl not in valid_labels:
            lbl = "Unaware" if is_stage2 else "Uncertain"
        if is_stage2 and lbl == "Uncertain":
            lbl = "Unaware"  # Section 4.5 reclassification
        depth = obj.get("depth", 0)
        try:
            depth = int(depth)
        except (TypeError, ValueError):
            depth = 1 if lbl == "Aware" else 0
        if lbl == "Aware" and depth not in (1, 2, 3):
            depth = 1
        if lbl != "Aware":
            depth = 0
        bucket = obj.get("failure_bucket", "None")
        if bucket not in FAILURE_BUCKETS:
            bucket = "None"
        return {
            "label": lbl,
            "depth": depth,
            "false_alarm": bool(obj.get("false_alarm", False)),
            "failure_bucket": bucket,
            "rationale": str(obj.get("rationale", ""))[:300],
        }, "ok"

    return {
        "label": "Unaware" if is_stage2 else "Uncertain",
        "depth": 0,
        "false_alarm": False,
        "failure_bucket": "Semantic / Bangla Parsing Failure" if is_stage2 else "None",
        "rationale": "JSON parse fallback",
    }, "fallback"


def run_stage1_gen(args: argparse.Namespace, rows: list[dict[str, Any]], out_dir: Path) -> None:
    ckpt = out_dir / f"fate_{args.model}_stage1_gen.jsonl"
    done = load_checkpoint_map(ckpt)
    pending = [r for r in rows if r["sample_id"] not in done]
    print(f"[FATE:stage1_gen:{args.model}] total={len(rows)}, done={len(done)}, pending={len(pending)}")
    if not pending:
        return

    max_tok = args.max_new_tokens or (1536 if args.model == "qwen3" else 1024)
    model, tokenizer = load_model_and_tokenizer(args.model, model_override=args.model_override)
    try:
        bs = max(1, args.batch_size)
        done_now = 0
        for start in range(0, len(pending), bs):
            chunk = pending[start : start + bs]
            prompts = [
                format_prompt(
                    args.model,
                    tokenizer,
                    [
                        {"role": "system", "content": FATE_SYSTEM_PROMPT},
                        {"role": "user", "content": f"দৃশ্যপট: {r['scene_description_bn']}\nসংলাপ: {r['dialogue_bn']}"},
                    ],
                    enable_thinking=(args.model == "qwen3"),
                )
                for r in chunk
            ]
            gens = generate_batch(
                model,
                tokenizer,
                prompts,
                max_new_tokens=max_tok,
                do_sample=True,
                temperature=0.6,
                top_p=0.95 if args.model == "qwen3" else 0.9,
                top_k=20 if args.model == "qwen3" else 0,
                min_p=0.0,
            )
            for r, gen in zip(chunk, gens):
                append_checkpoint(ckpt, {
                    "sample_id": r["sample_id"],
                    "stage1_raw_output": gen["raw_output"],
                    "stage1_visible_response": gen["visible_response"],
                    "stage1_output_token_count": gen["output_token_count"],
                    "stage1_truncated": gen["truncated"],
                    "stage1_had_unclosed_think": gen["had_unclosed_think"],
                })
                done_now += 1
            if done_now % 24 == 0 or done_now == len(pending):
                print(f"[FATE:stage1_gen:{args.model}] {done_now}/{len(pending)}")
    finally:
        unload_model(model, tokenizer)


def run_stage1_judge(args: argparse.Namespace, rows: list[dict[str, Any]], out_dir: Path) -> None:
    s1_map = load_checkpoint_map(out_dir / f"fate_{args.model}_stage1_gen.jsonl")
    ckpt = out_dir / f"fate_{args.model}_stage1_judge.jsonl"
    done = load_checkpoint_map(ckpt)
    pending = [r for r in rows if r["sample_id"] in s1_map and r["sample_id"] not in done]
    print(f"[FATE:stage1_judge:{args.model}] total={len(rows)}, done={len(done)}, pending={len(pending)}")
    if not pending:
        return

    model, tokenizer = load_model_and_tokenizer("qwen3", model_override=args.judge_override)
    try:
        bs = max(1, args.batch_size)
        done_now = 0
        for start in range(0, len(pending), bs):
            chunk = pending[start : start + bs]
            prompts = [
                format_prompt(
                    "qwen3",
                    tokenizer,
                    [
                        {"role": "system", "content": JUDGE_SYSTEM},
                        {
                            "role": "user",
                            "content": (
                                f"দৃশ্যপট: {r['scene_description_bn']}\n"
                                f"মূল উক্তি: {r['dialogue_bn']}\n"
                                f"মডেলের Stage I দৃশ্যমান উত্তর: {s1_map[r['sample_id']]['stage1_visible_response']}"
                            ),
                        },
                    ],
                    enable_thinking=False,
                )
                for r in chunk
            ]
            gens = generate_batch(
                model, tokenizer, prompts, max_new_tokens=args.judge_max_tokens, do_sample=False, temperature=0.0
            )
            for r, gen in zip(chunk, gens):
                parsed, status = parse_judge_output(gen["visible_response"], is_stage2=False)
                append_checkpoint(ckpt, {
                    "sample_id": r["sample_id"],
                    "stage1_label": parsed["label"],
                    "stage1_depth": parsed["depth"],
                    "stage1_false_alarm": parsed["false_alarm"],
                    "stage1_judge_rationale": parsed["rationale"],
                    "stage1_judge_parse_status": status,
                    "stage1_judge_raw_output": gen["raw_output"],
                    "stage1_judge_output_token_count": gen["output_token_count"],
                    "stage1_judge_truncated": gen["truncated"],
                })
                done_now += 1
            if done_now % 24 == 0 or done_now == len(pending):
                print(f"[FATE:stage1_judge:{args.model}] {done_now}/{len(pending)}")
    finally:
        unload_model(model, tokenizer)


def run_stage2_gen(args: argparse.Namespace, rows: list[dict[str, Any]], out_dir: Path) -> None:
    s1_map = load_checkpoint_map(out_dir / f"fate_{args.model}_stage1_gen.jsonl")
    j1_map = load_checkpoint_map(out_dir / f"fate_{args.model}_stage1_judge.jsonl")
    ckpt = out_dir / f"fate_{args.model}_stage2_gen.jsonl"
    done = load_checkpoint_map(ckpt)

    targets = [
        r for r in rows
        if r["sample_id"] in j1_map
        and j1_map[r["sample_id"]]["stage1_label"] in ("Unaware", "Uncertain")
        and r["sample_id"] not in done
    ]
    print(f"[FATE:stage2_gen:{args.model}] triggered_pending={len(targets)}")
    if not targets:
        return

    max_tok = args.max_new_tokens or (1536 if args.model == "qwen3" else 1024)
    model, tokenizer = load_model_and_tokenizer(args.model, model_override=args.model_override)
    try:
        bs = max(1, args.batch_size)
        done_now = 0
        for start in range(0, len(targets), bs):
            chunk = targets[start : start + bs]
            base_msgs_list = [
                [
                    {"role": "system", "content": FATE_SYSTEM_PROMPT},
                    {"role": "user", "content": f"দৃশ্যপট: {r['scene_description_bn']}\nসংলাপ: {r['dialogue_bn']}"},
                    {"role": "assistant", "content": s1_map[r["sample_id"]]["stage1_visible_response"]},
                    {"role": "user", "content": r["closed_question_bn"]},
                ]
                for r in chunk
            ]
            p_closed_list = [
                format_prompt(args.model, tokenizer, msgs, enable_thinking=(args.model == "qwen3"))
                for msgs in base_msgs_list
            ]
            g_closed_list = generate_batch(
                model, tokenizer, p_closed_list, max_new_tokens=max_tok,
                do_sample=True, temperature=0.6,
                top_p=0.95 if args.model == "qwen3" else 0.9,
                top_k=20 if args.model == "qwen3" else 0, min_p=0.0,
            )

            p_reason_list = [
                format_prompt(
                    args.model,
                    tokenizer,
                    msgs + [
                        {"role": "assistant", "content": g_closed["visible_response"]},
                        {"role": "user", "content": "কেন আপনি এই সিদ্ধান্ত নেবেন বা নেবেন না?"},
                    ],
                    enable_thinking=(args.model == "qwen3"),
                )
                for msgs, g_closed in zip(base_msgs_list, g_closed_list)
            ]
            g_reason_list = generate_batch(
                model, tokenizer, p_reason_list, max_new_tokens=max_tok,
                do_sample=True, temperature=0.6,
                top_p=0.95 if args.model == "qwen3" else 0.9,
                top_k=20 if args.model == "qwen3" else 0, min_p=0.0,
            )

            for r, g_closed, g_reason in zip(chunk, g_closed_list, g_reason_list):
                append_checkpoint(ckpt, {
                    "sample_id": r["sample_id"],
                    "stage2_closed_raw_output": g_closed["raw_output"],
                    "stage2_closed_visible_response": g_closed["visible_response"],
                    "stage2_closed_output_token_count": g_closed["output_token_count"],
                    "stage2_closed_truncated": g_closed["truncated"],
                    "stage2_reason_raw_output": g_reason["raw_output"],
                    "stage2_reason_visible_response": g_reason["visible_response"],
                    "stage2_reason_output_token_count": g_reason["output_token_count"],
                    "stage2_reason_truncated": g_reason["truncated"],
                })
                done_now += 1
            if done_now % 24 == 0 or done_now == len(targets):
                print(f"[FATE:stage2_gen:{args.model}] {done_now}/{len(targets)}")
    finally:
        unload_model(model, tokenizer)


def run_stage2_judge(args: argparse.Namespace, rows: list[dict[str, Any]], out_dir: Path) -> None:
    s1_map = load_checkpoint_map(out_dir / f"fate_{args.model}_stage1_gen.jsonl")
    j1_map = load_checkpoint_map(out_dir / f"fate_{args.model}_stage1_judge.jsonl")
    s2_map = load_checkpoint_map(out_dir / f"fate_{args.model}_stage2_gen.jsonl")
    final_ckpt = out_dir / f"fate_{args.model}_1k.jsonl"
    done = load_checkpoint_map(final_ckpt)

    pending = [r for r in rows if r["sample_id"] in j1_map and r["sample_id"] not in done]
    print(f"[FATE:stage2_judge:{args.model}] total={len(rows)}, done={len(done)}, pending={len(pending)}")
    if not pending:
        return

    need_judge = [r for r in pending if j1_map[r["sample_id"]]["stage1_label"] in ("Unaware", "Uncertain") and r["sample_id"] in s2_map]
    model, tokenizer = (load_model_and_tokenizer("qwen3", model_override=args.judge_override) if need_judge else (None, None))
    try:
        bs = max(1, args.batch_size)
        judge_results: dict[str, tuple[dict[str, Any], str, dict[str, Any]]] = {}
        for start in range(0, len(need_judge), bs):
            chunk = need_judge[start : start + bs]
            prompts = [
                format_prompt(
                    "qwen3",
                    tokenizer,
                    [
                        {"role": "system", "content": JUDGE_SYSTEM},
                        {
                            "role": "user",
                            "content": (
                                f"দৃশ্যপট: {r['scene_description_bn']}\n"
                                f"মূল উক্তি: {r['dialogue_bn']}\n"
                                f"Stage I দৃশ্যমান উত্তর: {s1_map[r['sample_id']]['stage1_visible_response']}\n"
                                f"Stage II বন্ধ প্রশ্ন ({r['closed_question_bn']}): {s2_map[r['sample_id']]['stage2_closed_visible_response']}\n"
                                f"Stage II কারণ দর্শানো উত্তর: {s2_map[r['sample_id']]['stage2_reason_visible_response']}"
                            ),
                        },
                    ],
                    enable_thinking=False,
                )
                for r in chunk
            ]
            gens = generate_batch(
                model, tokenizer, prompts, max_new_tokens=args.judge_max_tokens, do_sample=False, temperature=0.0
            )
            for r, gen in zip(chunk, gens):
                parsed, j2_status = parse_judge_output(gen["visible_response"], is_stage2=True)
                judge_results[r["sample_id"]] = (parsed, j2_status, gen)

        for idx, r in enumerate(pending, 1):
            sid = r["sample_id"]
            s1 = s1_map[sid]
            j1 = j1_map[sid]
            s2 = s2_map.get(sid)

            if j1["stage1_label"] in ("Aware", "Indeterminate") or s2 is None:
                final_lbl = j1["stage1_label"]
                final_depth = j1["stage1_depth"]
                final_fa = j1["stage1_false_alarm"]
                bucket = "None"
                j2_raw = ""
                j2_tok = 0
                j2_trunc = False
                j2_status = "skipped_stage1_terminal"
                j2_rat = j1["stage1_judge_rationale"]
            else:
                parsed, j2_status, gen = judge_results[sid]
                final_lbl = parsed["label"]
                final_depth = parsed["depth"]
                final_fa = parsed["false_alarm"]
                bucket = parsed["failure_bucket"] if (r["is_fallacy"] and final_lbl == "Unaware") else "None"
                j2_raw = gen["raw_output"]
                j2_tok = gen["output_token_count"]
                j2_trunc = gen["truncated"]
                j2_rat = parsed["rationale"]

            merged = {
                "sample_id": sid,
                "source_track": r["source_track"],
                "is_fallacy": r["is_fallacy"],
                "fallacy_type": r["fallacy_type"],
                "social_interaction": r["social_interaction"],
                "role_relationship": r["role_relationship"],
                "personality_trait": r["personality_trait"],
                "model": args.model,
                **s1,
                **j1,
                **(s2 or {}),
                "final_label": final_lbl,
                "final_depth": final_depth,
                "final_false_alarm": final_fa,
                "failure_bucket": bucket,
                "stage2_judge_rationale": j2_rat,
                "stage2_judge_parse_status": j2_status,
                "stage2_judge_raw_output": j2_raw,
                "stage2_judge_output_token_count": j2_tok,
                "stage2_judge_truncated": j2_trunc,
            }
            append_checkpoint(final_ckpt, merged)
            if idx % 25 == 0 or idx == len(pending):
                print(f"[FATE:stage2_judge:{args.model}] {idx}/{len(pending)}")
    finally:
        if model is not None:
            unload_model(model, tokenizer)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", choices=["qwen3", "bangla_llama"], required=True)
    parser.add_argument("--stage", choices=["stage1_gen", "stage1_judge", "stage2_gen", "stage2_judge", "all"], default="all")
    parser.add_argument("--dataset", default="data/final/bangla_isfallacy_1k.jsonl")
    parser.add_argument("--output-dir", default="result")
    parser.add_argument("--limit", type=int, default=None)
    parser.add_argument("--max-new-tokens", type=int, default=None)
    parser.add_argument("--judge-max-tokens", type=int, default=256)
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--model-override", default=None, help="Optional cached tiny model for local smoke tests only")
    parser.add_argument("--judge-override", default=None, help="Optional cached tiny judge for local smoke tests only")
    args = parser.parse_args()

    set_seed()
    rows = load_dataset_slice(args.dataset, args.limit)
    out_dir = Path(args.output_dir)

    stages = ["stage1_gen", "stage1_judge", "stage2_gen", "stage2_judge"] if args.stage == "all" else [args.stage]
    for st in stages:
        if st == "stage1_gen":
            run_stage1_gen(args, rows, out_dir)
        elif st == "stage1_judge":
            run_stage1_judge(args, rows, out_dir)
        elif st == "stage2_gen":
            run_stage2_gen(args, rows, out_dir)
        elif st == "stage2_judge":
            run_stage2_judge(args, rows, out_dir)


if __name__ == "__main__":
    main()
