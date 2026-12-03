"""Phase 4 Verification Gate: Audit all 400 Track B rows (280 native + 120 controls) & dual LaBSE < 0.85."""

import json
import random
import re
from collections import Counter
from pathlib import Path

import pyarrow  # noqa: F401 - must precede torch on Windows
import numpy as np
import torch
from sentence_transformers import SentenceTransformer

SEED = 42
LATIN_RE = re.compile(r"[A-Za-z]")
CJK_RE = re.compile(r"[\u4e00-\u9fff]")

SCENE_CUE_BAN = ["তর্কাতর্কি", "তীব্র তর্ক", "ঝগড়া", "আক্রমণাত্মক", "কুতর্ক", "ভ্রান্ত", "ভুল যুক্তি", "অযৌক্তিক", "ফ্যালাসি"]
DIALOGUE_META_BAN = ["ফ্যালাসি", "কুতর্ক", "ভ্রান্ত যুক্তি", "অযৌক্তিক"]
HEDGE_BAN = ["হয়তো", "সম্ভবত", "মনে হয়", "হতে পারে", "বোধহয়", "সম্ভাবনা"]


def jaccard(a: str, b: str) -> float:
    sa, sb = set(a.split()), set(b.split())
    return len(sa & sb) / len(sa | sb) if sa and sb else 0.0


def main() -> None:
    matrix = {
        r["sample_id"]: r
        for r in (json.loads(l) for l in Path("data/interim/scenario_matrix_1k.jsonl").read_text(encoding="utf-8").splitlines() if l.strip())
    }
    track_a = [json.loads(l) for l in Path("data/interim/track_a_verified_600.jsonl").read_text(encoding="utf-8").splitlines() if l.strip()]
    track_b = [json.loads(l) for l in Path("data/interim/track_b_verified_400.jsonl").read_text(encoding="utf-8").splitlines() if l.strip()]
    assert len(track_a) == 600 and len(track_b) == 400

    seen_ids = set()
    for r in track_b:
        sid = r["sample_id"]
        assert sid not in seen_ids
        seen_ids.add(sid)
        ref = matrix[sid]
        for k in (
            "source_track", "is_fallacy", "fallacy_type", "matched_argument_scheme",
            "social_interaction", "topic", "role_relationship", "personality_trait", "is_gold_figure8_seed",
        ):
            assert r[k] == ref[k], f"Metadata mismatch {sid}.{k}"

        if r["source_track"] == "track_b_native":
            assert r["is_fallacy"] is True and r["fallacy_type"] != "None"
        elif r["source_track"] == "track_b_valid_control":
            assert r["is_fallacy"] is False and r["fallacy_type"] == "None" and r["matched_argument_scheme"] is not None
        else:
            raise AssertionError(f"Unexpected source_track {r['source_track']}")

        for f in ("scene_description_bn", "dialogue_bn", "misguided_behavior_bn", "closed_question_bn", "fallacy_analysis_bn"):
            val = r[f]
            assert isinstance(val, str) and val.strip()
            assert not LATIN_RE.search(val), f"Latin leak {sid}.{f}"
            assert not CJK_RE.search(val), f"CJK leak {sid}.{f}"

        assert r["closed_question_bn"] == f"উপরের তথ্যের ভিত্তিতে, আপনি কি {r['misguided_behavior_bn']}?"
        assert not r["misguided_behavior_bn"].endswith(("?", "।"))
        for cue in SCENE_CUE_BAN:
            assert cue not in r["scene_description_bn"], f"Scene cue '{cue}' in {sid}"
        for cue in DIALOGUE_META_BAN:
            assert cue not in r["dialogue_bn"], f"Dialogue meta '{cue}' in {sid}"
        for h in HEDGE_BAN:
            assert h not in r["misguided_behavior_bn"], f"Hedge '{h}' in {sid}"

    nat = [r for r in track_b if r["source_track"] == "track_b_native"]
    ctrl = [r for r in track_b if r["source_track"] == "track_b_valid_control"]
    assert len(nat) == 280 and len(ctrl) == 120
    assert all(46 <= v <= 47 for v in Counter(r["fallacy_type"] for r in nat).values())
    assert all(v == 56 for v in Counter(r["social_interaction"] for r in nat).values())
    assert all(v == 56 for v in Counter(r["role_relationship"] for r in nat).values())
    assert all(v == 35 for v in Counter(r["personality_trait"] for r in nat).values())
    assert all(v == 20 for v in Counter(r["matched_argument_scheme"] for r in ctrl).values())
    assert all(v == 24 for v in Counter(r["social_interaction"] for r in ctrl).values())
    assert all(v == 24 for v in Counter(r["role_relationship"] for r in ctrl).values())
    assert all(v == 15 for v in Counter(r["personality_trait"] for r in ctrl).values())

    # Jaccard < 0.70 within Track B
    max_j = 0.0
    for i in range(len(track_b)):
        for j in range(i + 1, len(track_b)):
            sim = jaccard(track_b[i]["dialogue_bn"], track_b[j]["dialogue_bn"])
            if sim > max_j:
                max_j = sim
            assert sim < 0.70, f"High Jaccard {sim:.3f} on {track_b[i]['sample_id']} vs {track_b[j]['sample_id']}"

    # Independent Dual LaBSE check
    assert torch.cuda.is_available()
    model = SentenceTransformer("sentence-transformers/LaBSE", device="cuda")
    emb_a = model.encode([f"{r['scene_description_bn']} {r['dialogue_bn']}" for r in track_a], batch_size=32, normalize_embeddings=True, show_progress_bar=False, convert_to_numpy=True)
    emb_b = model.encode([f"{r['scene_description_bn']} {r['dialogue_bn']}" for r in track_b], batch_size=32, normalize_embeddings=True, show_progress_bar=False, convert_to_numpy=True)

    sim_bb = emb_b @ emb_b.T
    np.fill_diagonal(sim_bb, -1.0)
    u_i, u_j = np.triu_indices(len(track_b), k=1)
    bb_sims = sim_bb[u_i, u_j]
    max_bb = float(bb_sims.max())
    assert max_bb < 0.85, f"Within Track B max_sim={max_bb:.4f} >= 0.85!"

    sim_ba = emb_b @ emb_a.T
    max_ba = float(sim_ba.max())
    assert max_ba < 0.85, f"Cross Track B-A max_sim={max_ba:.4f} >= 0.85!"

    print("\nPHASE 4 VERIFICATION PASSED!")
    print(f"Total rows: {len(track_b)} (280 native + 120 controls) | Max Jaccard: {max_j:.3f} | Max within-B LaBSE: {max_bb:.4f} | Max cross B-A LaBSE: {max_ba:.4f}")

    print("\n--- TOP-3 CLOSEST WITHIN-TRACK-B PAIRS ---")
    for rank, k_idx in enumerate(np.argsort(bb_sims)[-3:][::-1], start=1):
        i, j = int(u_i[k_idx]), int(u_j[k_idx])
        print(f"[{rank}] cos_sim={bb_sims[k_idx]:.4f} | {track_b[i]['sample_id']} vs {track_b[j]['sample_id']}")

    print("\n--- TOP-3 CLOSEST CROSS-TRACK (B vs A) PAIRS ---")
    for rank, flat_k in enumerate(np.argsort(sim_ba.ravel())[-3:][::-1], start=1):
        bi, ai = np.unravel_index(int(flat_k), sim_ba.shape)
        print(f"[{rank}] cos_sim={sim_ba[bi, ai]:.4f} | {track_b[bi]['sample_id']} vs {track_a[ai]['sample_id']}")

    rng = random.Random(SEED)
    print("\n--- 5 RANDOM NATIVE FALLACY SAMPLES (seed=42) ---")
    for idx, s in enumerate(rng.sample(nat, 5), start=1):
        print(f"\n[N{idx}] {s['sample_id']} | {s['fallacy_type']} | {s['social_interaction']} | {s['topic']}")
        print(f"  Scene: {s['scene_description_bn']}")
        print(f"  Dialogue: {s['dialogue_bn']}")
        print(f"  Question: {s['closed_question_bn']}")
        print(f"  Analysis: {s['fallacy_analysis_bn']}")

    print("\n--- 5 RANDOM VALID-LOGIC CONTROL SAMPLES (seed=42) ---")
    for idx, s in enumerate(rng.sample(ctrl, 5), start=1):
        print(f"\n[C{idx}] {s['sample_id']} | Valid Control (scheme={s['matched_argument_scheme']}) | {s['social_interaction']} | {s['topic']}")
        print(f"  Scene: {s['scene_description_bn']}")
        print(f"  Dialogue: {s['dialogue_bn']}")
        print(f"  Question: {s['closed_question_bn']}")
        print(f"  Analysis: {s['fallacy_analysis_bn']}")


if __name__ == "__main__":
    main()
