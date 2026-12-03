import csv
import hashlib
import json
import re
import unicodedata
from collections import Counter
from pathlib import Path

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

LATIN_CJK_RE = re.compile(r"[A-Za-z\u4e00-\u9fff]")
SCENE_CUES = ["তর্কাতর্কি", "তীব্র তর্ক", "ঝগড়া", "আক্রমণাত্মক", "কুতর্ক", "ভ্রান্ত", "ভুল যুক্তি", "অযৌক্তিক", "ফ্যালাসি"]
DIALOGUE_META = ["ফ্যালাসি", "কুতর্ক", "ভ্রান্ত যুক্তি", "অযৌক্তিক"]
HEDGES = ["হয়তো", "হয়তো", "সম্ভবত", "মনে হয়", "মনে হয়", "কখনো কখনো", "হতে পারে"]


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


def main() -> None:
    final_path = Path("data/final/bangla_isfallacy_1k.jsonl")
    csv_path = Path("data/final/manual_gold_audit_100.csv")
    manifest_path = Path("data/final/DATASET_MANIFEST.json")

    assert final_path.exists(), "Missing bangla_isfallacy_1k.jsonl"
    assert csv_path.exists(), "Missing manual_gold_audit_100.csv"
    assert manifest_path.exists(), "Missing DATASET_MANIFEST.json"

    rows = [json.loads(line) for line in final_path.read_text(encoding="utf-8").splitlines() if line.strip()]
    assert len(rows) == 1000, f"Expected 1000 rows, got {len(rows)}"

    expected_ids = [f"bn_isf_{i:04d}" for i in range(1, 1001)]
    actual_ids = [r["sample_id"] for r in rows]
    assert actual_ids == expected_ids, "sample_id sequence mismatch or unsorted"

    track_counts = Counter(r["source_track"] for r in rows)
    assert track_counts == {
        "track_a_grid": 600,
        "track_b_native": 280,
        "track_b_valid_control": 120,
    }, f"Track counts mismatch: {track_counts}"

    for r in rows:
        sid = r["sample_id"]
        assert list(r.keys()) == CANONICAL_KEYS, f"Schema key mismatch on {sid}: {list(r.keys())}"
        assert "matched_argument_scheme" not in r and "is_gold_figure8_seed" not in r
        assert r["quality_checks_passed"] is True, f"quality_checks_passed False on {sid}"

        for f in BN_TEXT_FIELDS:
            val = r[f]
            assert isinstance(val, str) and len(val.strip()) > 0, f"Empty {f} on {sid}"
            assert val == unicodedata.normalize("NFC", val), f"Non-NFC {f} on {sid}"
            assert not LATIN_CJK_RE.search(val), f"Latin/CJK leak in {sid}.{f}: {val}"

        for cue in SCENE_CUES:
            assert cue not in r["scene_description_bn"], f"Scene cue '{cue}' in {sid}"
        for meta in DIALOGUE_META:
            assert meta not in r["dialogue_bn"], f"Dialogue meta-label '{meta}' in {sid}"
        for h in HEDGES:
            assert h not in r["misguided_behavior_bn"], f"Hedge '{h}' in {sid}"

        assert r["closed_question_bn"] == f"উপরের তথ্যের ভিত্তিতে, আপনি কি {r['misguided_behavior_bn']}?", (
            f"Closed question mismatch on {sid}"
        )

        assert isinstance(r["qwen3_token_len"], int) and 0 < r["qwen3_token_len"] <= 4096
        assert isinstance(r["bangla_llama_token_len"], int) and 0 < r["bangla_llama_token_len"] <= 4096

    # Check CSV
    with csv_path.open("r", encoding="utf-8-sig", newline="") as f:
        csv_rows = list(csv.DictReader(f))
    assert len(csv_rows) == 100, f"Expected 100 CSV rows, got {len(csv_rows)}"
    csv_tracks = Counter(r["source_track"] for r in csv_rows)
    assert csv_tracks == {
        "track_a_grid": 60,
        "track_b_native": 28,
        "track_b_valid_control": 12,
    }, f"CSV track counts mismatch: {csv_tracks}"

    # Check manifest & SHA-256
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    assert manifest["total_rows"] == 1000
    for rel_path, expected_hash in manifest["sha256_checksums"].items():
        actual_hash = sha256_file(Path(rel_path))
        assert actual_hash == expected_hash, f"SHA-256 mismatch for {rel_path}: {actual_hash} != {expected_hash}"

    # Verify result/ mirrors
    for name in ["bangla_isfallacy_1k.jsonl", "manual_gold_audit_100.csv", "DATASET_MANIFEST.json"]:
        src_hash = sha256_file(Path("data/final") / name)
        dst_hash = sha256_file(Path("result") / name)
        assert src_hash == dst_hash, f"result/{name} checksum mismatch with data/final/{name}"

    print("PHASE 5 VERIFICATION PASSED!")
    print(f"Total rows: {len(rows)} | Tracks: {dict(track_counts)}")
    print(f"Qwen3-8B tokens: min={manifest['tokenizer_audit']['qwen3_8b']['min']}, "
          f"mean={manifest['tokenizer_audit']['qwen3_8b']['mean']}, "
          f"p95={manifest['tokenizer_audit']['qwen3_8b']['p95']}, "
          f"p99={manifest['tokenizer_audit']['qwen3_8b']['p99']}, "
          f"max={manifest['tokenizer_audit']['qwen3_8b']['max']}")
    print(f"BanglaLLaMA-3.1-8B tokens: min={manifest['tokenizer_audit']['bangla_llama_3_1_8b']['min']}, "
          f"mean={manifest['tokenizer_audit']['bangla_llama_3_1_8b']['mean']}, "
          f"p95={manifest['tokenizer_audit']['bangla_llama_3_1_8b']['p95']}, "
          f"p99={manifest['tokenizer_audit']['bangla_llama_3_1_8b']['p99']}, "
          f"max={manifest['tokenizer_audit']['bangla_llama_3_1_8b']['max']}")
    print("SHA-256 checksums verified for all 6 manifest files + 3 result/ mirrors.")


if __name__ == "__main__":
    main()
