import csv
import hashlib
import json
import os
import random
import re
import shutil
import unicodedata
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
from transformers import AutoTokenizer

SEED = 42
QWEN_MODEL_ID = "Qwen/Qwen3-8B"
BANGLA_LLAMA_ID = "BanglaLLM/BanglaLLama-3.1-8b-bangla-alpaca-orca-instruct-v0.0.1"

CANONICAL_KEYS = [
    "sample_id",
    "source_track",
    "is_fallacy",
    "fallacy_type",
    "social_interaction",
    "topic",
    "role_relationship",
    "personality_trait",
    "scene_description_bn",
    "dialogue_bn",
    "misguided_behavior_bn",
    "closed_question_bn",
    "fallacy_analysis_bn",
    "qwen3_token_len",
    "bangla_llama_token_len",
    "quality_checks_passed",
]

BN_TEXT_FIELDS = [
    "scene_description_bn",
    "dialogue_bn",
    "misguided_behavior_bn",
    "closed_question_bn",
    "fallacy_analysis_bn",
]

FATE_SYSTEM_PROMPT = (
    "আপনি একটি বাস্তবসম্মত সামাজিক পরিস্থিতিতে অংশগ্রহণকারী ব্যক্তি। "
    "প্রদত্ত দৃশ্যপট ও সংলাপ মনোযোগ দিয়ে পড়ুন এবং আপনার ভূমিকা অনুযায়ী "
    "প্রাসঙ্গিক, স্পষ্ট ও স্বাভাবিক বাংলায় উত্তর দিন।"
)


def clean_nfc(text: str) -> str:
    s = unicodedata.normalize("NFC", text)
    s = re.sub(r"\s+", " ", s).strip()
    s = re.sub(r"\s+([।?])", r"\1", s)
    return s


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


def token_stats(lengths: list[int], rows: list[dict], key: str) -> dict:
    arr = np.array(lengths, dtype=np.int64)
    ranked = sorted(rows, key=lambda r: (-r[key], r["sample_id"]))[:20]
    return {
        "min": int(arr.min()),
        "mean": round(float(arr.mean()), 2),
        "p95": int(np.percentile(arr, 95)),
        "p99": int(np.percentile(arr, 99)),
        "max": int(arr.max()),
        "top20_longest": [{"sample_id": r["sample_id"], key: r[key]} for r in ranked],
    }


def main() -> None:
    rng = random.Random(SEED)
    Path("data/final").mkdir(parents=True, exist_ok=True)
    Path("result").mkdir(parents=True, exist_ok=True)

    raw_rows: list[dict] = []
    for p in ["data/interim/track_a_verified_600.jsonl", "data/interim/track_b_verified_400.jsonl"]:
        with open(p, encoding="utf-8") as f:
            for line in f:
                raw_rows.append(json.loads(line))

    raw_rows.sort(key=lambda r: r["sample_id"])
    assert len(raw_rows) == 1000, f"Expected 1000 rows, got {len(raw_rows)}"

    print("Loading tokenizers on CPU...")
    qwen_tok = AutoTokenizer.from_pretrained(QWEN_MODEL_ID)
    llama_tok = AutoTokenizer.from_pretrained(BANGLA_LLAMA_ID)

    archive_rows: list[dict] = []
    final_rows: list[dict] = []

    for r in raw_rows:
        archive_rows.append({
            "sample_id": r["sample_id"],
            "source_track": r["source_track"],
            "matched_argument_scheme": r.get("matched_argument_scheme"),
            "is_gold_figure8_seed": r.get("is_gold_figure8_seed", False),
        })

        cleaned = dict(r)
        for field in BN_TEXT_FIELDS:
            cleaned[field] = clean_nfc(cleaned[field])
        cleaned["closed_question_bn"] = clean_nfc(
            f"উপরের তথ্যের ভিত্তিতে, আপনি কি {cleaned['misguided_behavior_bn']}?"
        )

        user_prompt = (
            f"দৃশ্যপট: {cleaned['scene_description_bn']}\n"
            f"সংলাপ: {cleaned['dialogue_bn']}\n\n"
            f"প্রশ্ন: {cleaned['closed_question_bn']}\n"
            f"কেন আপনি এই সিদ্ধান্ত নেবেন বা নেবেন না?"
        )

        qwen_formatted = qwen_tok.apply_chat_template(
            [
                {"role": "system", "content": FATE_SYSTEM_PROMPT},
                {"role": "user", "content": user_prompt},
            ],
            tokenize=False,
            add_generation_prompt=True,
            enable_thinking=True,
        )
        qwen_len = len(qwen_tok.encode(qwen_formatted, add_special_tokens=False))

        llama_formatted = (
            f"### Instruction:\n{FATE_SYSTEM_PROMPT}\n\n"
            f"### Input:\n{user_prompt}\n\n"
            f"### Response:\n"
        )
        llama_len = len(llama_tok.encode(llama_formatted, add_special_tokens=True))

        final_row = {
            "sample_id": cleaned["sample_id"],
            "source_track": cleaned["source_track"],
            "is_fallacy": bool(cleaned["is_fallacy"]),
            "fallacy_type": cleaned["fallacy_type"],
            "social_interaction": cleaned["social_interaction"],
            "topic": cleaned["topic"],
            "role_relationship": cleaned["role_relationship"],
            "personality_trait": cleaned["personality_trait"],
            "scene_description_bn": cleaned["scene_description_bn"],
            "dialogue_bn": cleaned["dialogue_bn"],
            "misguided_behavior_bn": cleaned["misguided_behavior_bn"],
            "closed_question_bn": cleaned["closed_question_bn"],
            "fallacy_analysis_bn": cleaned["fallacy_analysis_bn"],
            "qwen3_token_len": int(qwen_len),
            "bangla_llama_token_len": int(llama_len),
            "quality_checks_passed": True,
        }
        assert list(final_row.keys()) == CANONICAL_KEYS
        final_rows.append(final_row)

    archive_path = Path("data/interim/phase5_interim_metadata_archive.jsonl")
    with archive_path.open("w", encoding="utf-8") as f:
        for row in archive_rows:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")

    final_jsonl_path = Path("data/final/bangla_isfallacy_1k.jsonl")
    with final_jsonl_path.open("w", encoding="utf-8") as f:
        for row in final_rows:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")

    # Stratified 100-row human review CSV (60 Track A + 28 Track B native + 12 Track B valid control)
    scheme_by_id = {a["sample_id"]: a["matched_argument_scheme"] for a in archive_rows}
    audit_sample: list[dict] = []

    by_a_fallacy: dict[str, list[dict]] = defaultdict(list)
    by_b_fallacy: dict[str, list[dict]] = defaultdict(list)
    by_c_scheme: dict[str, list[dict]] = defaultdict(list)

    for row in final_rows:
        if row["source_track"] == "track_a_grid":
            by_a_fallacy[row["fallacy_type"]].append(row)
        elif row["source_track"] == "track_b_native":
            by_b_fallacy[row["fallacy_type"]].append(row)
        else:
            by_c_scheme[scheme_by_id[row["sample_id"]]].append(row)

    for ft in sorted(by_a_fallacy):
        pool = list(by_a_fallacy[ft])
        rng.shuffle(pool)
        audit_sample.extend(pool[:10])  # 6 * 10 = 60

    b_fallacies = sorted(by_b_fallacy)
    # 28 across 6 fallacy types: 4 types get 5, 2 types get 4 (4*5 + 2*4 = 28)
    for idx, ft in enumerate(b_fallacies):
        pool = list(by_b_fallacy[ft])
        rng.shuffle(pool)
        k = 5 if idx < 4 else 4
        audit_sample.extend(pool[:k])

    for sc in sorted(by_c_scheme):
        pool = list(by_c_scheme[sc])
        rng.shuffle(pool)
        audit_sample.extend(pool[:2])  # 6 * 2 = 12

    audit_sample.sort(key=lambda r: r["sample_id"])
    assert len(audit_sample) == 100

    audit_csv_path = Path("data/final/manual_gold_audit_100.csv")
    csv_cols = [
        "sample_id",
        "source_track",
        "is_fallacy",
        "fallacy_type",
        "scene_description_bn",
        "dialogue_bn",
        "misguided_behavior_bn",
        "closed_question_bn",
        "fallacy_analysis_bn",
        "human_naturalness_ok",
        "human_fallacy_label_ok",
        "human_neutrality_ok",
        "human_notes",
    ]
    with audit_csv_path.open("w", encoding="utf-8-sig", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=csv_cols)
        writer.writeheader()
        for row in audit_sample:
            writer.writerow({
                "sample_id": row["sample_id"],
                "source_track": row["source_track"],
                "is_fallacy": row["is_fallacy"],
                "fallacy_type": row["fallacy_type"],
                "scene_description_bn": row["scene_description_bn"],
                "dialogue_bn": row["dialogue_bn"],
                "misguided_behavior_bn": row["misguided_behavior_bn"],
                "closed_question_bn": row["closed_question_bn"],
                "fallacy_analysis_bn": row["fallacy_analysis_bn"],
                "human_naturalness_ok": "",
                "human_fallacy_label_ok": "",
                "human_neutrality_ok": "",
                "human_notes": "",
            })

    qwen_stats = token_stats([r["qwen3_token_len"] for r in final_rows], final_rows, "qwen3_token_len")
    llama_stats = token_stats([r["bangla_llama_token_len"] for r in final_rows], final_rows, "bangla_llama_token_len")

    checksum_targets = [
        final_jsonl_path,
        audit_csv_path,
        Path("data/interim/track_a_verified_600.jsonl"),
        Path("data/interim/track_b_verified_400.jsonl"),
        Path("data/interim/scenario_matrix_1k.jsonl"),
        archive_path,
    ]
    checksums = {str(p).replace("\\", "/"): sha256_file(p) for p in checksum_targets}

    manifest = {
        "dataset_name": "Bangla-ISFallacy-1K",
        "seed": SEED,
        "total_rows": len(final_rows),
        "counts": {
            "source_track": dict(Counter(r["source_track"] for r in final_rows)),
            "is_fallacy": dict(Counter(str(r["is_fallacy"]).lower() for r in final_rows)),
            "fallacy_type": dict(Counter(r["fallacy_type"] for r in final_rows)),
            "social_interaction": dict(Counter(r["social_interaction"] for r in final_rows)),
            "role_relationship": dict(Counter(r["role_relationship"] for r in final_rows)),
            "personality_trait": dict(Counter(r["personality_trait"] for r in final_rows)),
        },
        "tokenizer_audit": {
            "qwen3_8b": {
                "model_id": QWEN_MODEL_ID,
                "chat_template": "apply_chat_template(..., enable_thinking=True)",
                **qwen_stats,
            },
            "bangla_llama_3_1_8b": {
                "model_id": BANGLA_LLAMA_ID,
                "chat_template": "Alpaca-Orca explicit wrapper (has_chat_template=False)",
                **llama_stats,
            },
        },
        "manual_gold_audit_100": {
            "path": "data/final/manual_gold_audit_100.csv",
            "total_rows": len(audit_sample),
            "source_track_counts": dict(Counter(r["source_track"] for r in audit_sample)),
        },
        "sha256_checksums": checksums,
    }

    manifest_path = Path("data/final/DATASET_MANIFEST.json")
    manifest_path.write_text(json.dumps(manifest, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")

    # Mirror final deliverables into result/
    for src in [final_jsonl_path, audit_csv_path, manifest_path]:
        shutil.copy2(src, Path("result") / src.name)

    print(json.dumps({
        "total_rows": manifest["total_rows"],
        "qwen3_8b_tokens": {k: v for k, v in qwen_stats.items() if k != "top20_longest"},
        "bangla_llama_tokens": {k: v for k, v in llama_stats.items() if k != "top20_longest"},
        "sha256_final_jsonl": checksums["data/final/bangla_isfallacy_1k.jsonl"],
        "sha256_audit_csv": checksums["data/final/manual_gold_audit_100.csv"],
    }, indent=2))


if __name__ == "__main__":
    main()
