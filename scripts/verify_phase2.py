"""Phase 2 Verification Gate: Audit Track A Batches 1-3 (300 Bangla scenarios)."""

import json
import random
import re
from collections import Counter
from pathlib import Path

SEED = 42
LATIN_RE = re.compile(r"[A-Za-z]")
CJK_RE = re.compile(r"[\u4e00-\u9fff]")

SCENE_CUE_BAN = [
    "তর্কাতর্কি",
    "তীব্র তর্ক",
    "ঝগড়া",
    "আক্রমণাত্মক",
    "কুতর্ক",
    "ভ্রান্ত",
    "ভুল যুক্তি",
    "অযৌক্তিক",
    "ফ্যালাসি",
]

DIALOGUE_META_BAN = [
    "ফ্যালাসি",
    "কুতর্ক",
    "ভ্রান্ত যুক্তি",
    "অযৌক্তিক",
]

HEDGE_BAN = [
    "হয়তো",
    "সম্ভবত",
    "মনে হয়",
    "হতে পারে",
    "বোধহয়",
    "সম্ভাবনা",
]

REQUIRED_BN_FIELDS = [
    "scene_description_bn",
    "dialogue_bn",
    "misguided_behavior_bn",
    "closed_question_bn",
    "fallacy_analysis_bn",
]


def jaccard(a: str, b: str) -> float:
    sa = set(a.split())
    sb = set(b.split())
    if not sa or not sb:
        return 0.0
    return len(sa & sb) / len(sa | sb)


def main() -> None:
    matrix_path = Path("data/interim/scenario_matrix_1k.jsonl")
    matrix = {
        r["sample_id"]: r
        for r in (json.loads(l) for l in matrix_path.read_text(encoding="utf-8").splitlines() if l.strip())
    }

    all_rows: list[dict] = []
    seen_ids: set[str] = set()

    for b_idx in (1, 2, 3):
        p = Path(f"data/interim/track_a_batch_{b_idx:02d}.jsonl")
        assert p.exists(), f"Missing {p}"
        rows = [json.loads(l) for l in p.read_text(encoding="utf-8").splitlines() if l.strip()]
        assert len(rows) == 100, f"{p} has {len(rows)} rows, expected 100"

        f_counts = Counter(r["fallacy_type"] for r in rows)
        i_counts = Counter(r["social_interaction"] for r in rows)
        assert all(16 <= c <= 17 for c in f_counts.values()), f"Batch {b_idx} fallacy skew: {f_counts}"
        assert all(c == 20 for c in i_counts.values()), f"Batch {b_idx} interaction skew: {i_counts}"

        if b_idx == 1:
            seeds = [r for r in rows if r["is_gold_figure8_seed"]]
            assert len(seeds) == 6, f"Expected 6 Figure 8 seeds in batch 1, found {len(seeds)}"

        for r in rows:
            sid = r["sample_id"]
            assert sid not in seen_ids, f"Duplicate sample_id {sid}"
            seen_ids.add(sid)
            assert sid in matrix, f"Unknown sample_id {sid}"
            ref = matrix[sid]
            for k in (
                "source_track",
                "is_fallacy",
                "fallacy_type",
                "matched_argument_scheme",
                "social_interaction",
                "topic",
                "role_relationship",
                "personality_trait",
                "is_gold_figure8_seed",
            ):
                assert r[k] == ref[k], f"Metadata mismatch on {sid}.{k}: {r[k]} != {ref[k]}"
            assert r["source_track"] == "track_a_grid"
            assert r["is_fallacy"] is True

            for f in REQUIRED_BN_FIELDS:
                val = r.get(f)
                assert isinstance(val, str) and val.strip(), f"Empty/missing {f} on {sid}"
                assert not LATIN_RE.search(val), f"Latin char leak in {sid}.{f}: {val}"
                assert not CJK_RE.search(val), f"CJK char leak in {sid}.{f}: {val}"

            assert len(r["scene_description_bn"]) >= 40, f"Short scene_description_bn on {sid}"
            assert len(r["dialogue_bn"]) >= 40, f"Short dialogue_bn on {sid}"
            assert len(r["misguided_behavior_bn"]) >= 8, f"Short misguided_behavior_bn on {sid}"
            assert len(r["fallacy_analysis_bn"]) >= 40, f"Short fallacy_analysis_bn on {sid}"

            expected_q = f"উপরের তথ্যের ভিত্তিতে, আপনি কি {r['misguided_behavior_bn']}?"
            assert r["closed_question_bn"] == expected_q, f"closed_question_bn mismatch on {sid}"
            assert not r["misguided_behavior_bn"].endswith(("?", "।")), f"Trailing punct in misguided_behavior_bn on {sid}"

            for cue in SCENE_CUE_BAN:
                assert cue not in r["scene_description_bn"], f"Banned scene cue '{cue}' in {sid}"
            for cue in DIALOGUE_META_BAN:
                assert cue not in r["dialogue_bn"], f"Banned dialogue meta-label '{cue}' in {sid}"
            for h in HEDGE_BAN:
                assert h not in r["misguided_behavior_bn"], f"Banned hedge '{h}' in {sid}.misguided_behavior_bn"

        all_rows.extend(rows)

    assert len(all_rows) == 300
    assert Counter(r["fallacy_type"] for r in all_rows) == {
        "Appeal to Emotion": 50,
        "Faulty Generalization": 50,
        "Ad Hominem": 50,
        "Straw Man": 50,
        "Red Herring": 50,
        "False Dilemma": 50,
    }
    assert Counter(r["social_interaction"] for r in all_rows) == {
        "Exchange": 60,
        "Cooperation": 60,
        "Competition": 60,
        "Conflict": 60,
        "Accommodation": 60,
    }

    # Uniqueness & Jaccard < 0.70 pre-check on dialogue_bn and scene_description_bn
    dialogues = [r["dialogue_bn"] for r in all_rows]
    scenes = [r["scene_description_bn"] for r in all_rows]
    assert len(set(dialogues)) == 300, "Duplicate dialogue_bn found!"
    assert len(set(scenes)) == 300, "Duplicate scene_description_bn found!"

    max_j_diag = 0.0
    max_j_pair = None
    for i in range(len(all_rows)):
        for j in range(i + 1, len(all_rows)):
            sim = jaccard(dialogues[i], dialogues[j])
            if sim > max_j_diag:
                max_j_diag = sim
                max_j_pair = (all_rows[i]["sample_id"], all_rows[j]["sample_id"])
            assert sim < 0.70, (
                f"High dialogue Jaccard {sim:.3f} between {all_rows[i]['sample_id']} and {all_rows[j]['sample_id']}"
            )

    print("PHASE 2 VERIFICATION PASSED!")
    print(f"Total rows: {len(all_rows)} | Max dialogue Jaccard: {max_j_diag:.3f} ({max_j_pair})")
    print("\n--- 10 RANDOM SAMPLES (seed=42) ---")
    rng = random.Random(SEED)
    for idx, sample in enumerate(rng.sample(all_rows, 10), start=1):
        print(f"\n[{idx}] {sample['sample_id']} | {sample['fallacy_type']} | {sample['social_interaction']} | {sample['topic']} | {sample['role_relationship']} | {sample['personality_trait']}")
        print(f"  Scene: {sample['scene_description_bn']}")
        print(f"  Dialogue: {sample['dialogue_bn']}")
        print(f"  Question: {sample['closed_question_bn']}")
        print(f"  Analysis: {sample['fallacy_analysis_bn']}")


if __name__ == "__main__":
    main()
