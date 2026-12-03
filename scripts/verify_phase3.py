"""Phase 3 Verification Gate: Audit all 600 Track A rows, grounding, and LaBSE < 0.85."""

import json
import random
import re
from collections import Counter
from pathlib import Path

import pyarrow  # noqa: F401 - must be imported before torch on Windows to avoid DLL access violation
import numpy as np
import torch
from sentence_transformers import SentenceTransformer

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
DIALOGUE_META_BAN = ["ফ্যালাসি", "কুতর্ক", "ভ্রান্ত যুক্তি", "অযৌক্তিক"]
HEDGE_BAN = ["হয়তো", "সম্ভবত", "মনে হয়", "হতে পারে", "বোধহয়", "সম্ভাবনা"]

# Common Bangla action/function words allowed in misguided_behavior_bn without literal match
MB_STOPWORDS = {
    "উপরের", "তথ্যের", "ভিত্তিতে", "আপনি", "করবেন", "দেবেন", "নেবেন", "হবেন", "থাকবেন",
    "যাবেন", "রাখবেন", "মানবেন", "ছাড়বেন", "তুলবেন", "বলবেন", "শুনবেন", "পড়বেন", "চলবেন",
    "নিয়ে", "দিয়ে", "করে", "হয়ে", "থেকে", "সাথে", "কাছে", "বদলে", "ছাড়া", "উপর", "নিজে",
    "নিজের", "সব", "কোনো", "আর", "এবং", "ও", "বা", "না", "নয়", "কিংবা", "পুরো", "পুরোপুরি",
    "সম্পূর্ণ", "সকল", "সবাই", "অন্য", "নতুন", "পুরোনো", "বড়", "ছোট", "ভালো", "খারাপ",
    "প্রস্তাবটি", "প্রস্তাব", "সিদ্ধান্ত", "সিদ্ধান্তে", "দাবিটি", "দাবি", "পরামর্শটি", "পরামর্শ",
    "বিষয়টি", "বিষয়ে", "অনুরোধটি", "অনুরোধ", "শর্তটি", "শর্ত", "মতামত", "সম্মতি", "সমর্থন",
    "সায়", "বিরত", "প্রত্যাহার", "বাতিল", "বাদ", "ফিরিয়ে", "বন্ধ", "স্থগিত", "স্বীকার", "অস্বীকার",
    "মেনে", "ছেড়ে", "তুলে", "বেছে", "যাচাই", "বিবেচনা", "পুনর্বিবেচনা", "অপেক্ষা", "চেষ্টা",
    "কথা", "ভেবে", "তাকিয়ে", "এড়িয়ে", "উপেক্ষা", "ভেঙে", "গিয়ে", "এসে", "হতে", "করতে", "দিতে",
    "নিতে", "রাখতে", "পাঠাতে", "থাকতে", "মিলিয়ে", "দেখে", "শুনে", "বুঝে", "সই", "রাজি", "একমত",
    "বিরোধিতা", "আলোচনা", "প্রশ্ন", "উত্তর", "যুক্তি", "কারণ", "ক্ষেত্রে", "মাধ্যমে", "আগে", "পরে",
    "এখনই", "একাই", "হাতে", "মুখ", "কান", "পাশে", "ভেতরে", "বাইরে", "সমান", "অতিরিক্ত",
    "কার্যকারিতা", "গুণমান", "ন্যায্য", "বাস্তব", "অবাস্তব", "যৌক্তিক", "অপ্রাসঙ্গিক", "প্রয়োজনীয়",
    "করার", "হওয়ার", "নেওয়ার", "দেওয়ার", "করেই", "ছাড়াই", "সত্ত্বেও", "কেবল", "জন্য", "ধরনের",
    "আসবেন", "তোলা", "চাওয়া", "ধারণাটি", "পরিকল্পনা", "সংক্রান্ত", "বর্জন", "মানদণ্ড", "বিকল্প",
    "দক্ষতা", "ঝুঁকি", "স্বচ্ছ", "নিশ্চিত", "সম্মতি", "অবস্থান", "বিরুদ্ধে", "প্রস্তাবে", "সিদ্ধান্তটি",
    "অংশটি", "ব্যবস্থায়", "পদ্ধতি", "নীতিমালাটি", "অভ্যাসটি", "মতামতে", "পরীক্ষামূলক", "স্বাভাবিক",
    "সবার", "চেয়ে", "ভেবেই", "একই", "অন্যান্য", "নিজেদের", "বাধ্য", "বিচার", "ব্যবহারের", "কমানোর",
    "বাড়ানোর", "রাখার", "পাঠানোর", "খোলার", "করতে", "ছাড়া", "দিয়েই", "দেখেই", "কেনার", "নেওয়া",
    "দেওয়া", "করা", "হওয়া", "যাওয়া", "আসা", "থাকা", "পাওয়া", "চালাবেন", "মিলিয়ে", "ভেঙে",
}


def jaccard(a: str, b: str) -> float:
    sa, sb = set(a.split()), set(b.split())
    return len(sa & sb) / len(sa | sb) if sa and sb else 0.0


def check_grounding(rows: list[dict]) -> list[tuple[str, list[str]]]:
    flagged = []
    for r in rows:
        ctx = re.sub(r"[^\u0980-\u09FF\s]", " ", f"{r['scene_description_bn']} {r['dialogue_bn']}")
        ctx_roots = {w[:4] for w in ctx.split() if len(w) >= 3}
        mb_clean = re.sub(r"[^\u0980-\u09FF\s]", " ", r["misguided_behavior_bn"])
        missing = []
        for w in mb_clean.split():
            if len(w) < 4 or w in MB_STOPWORDS:
                continue
            if w[:4] not in ctx_roots and not any(w[:3] in cw for cw in ctx.split()):
                missing.append(w)
        if missing:
            flagged.append((r["sample_id"], missing))
    return flagged


def main() -> None:
    matrix_path = Path("data/interim/scenario_matrix_1k.jsonl")
    matrix = {
        r["sample_id"]: r
        for r in (json.loads(l) for l in matrix_path.read_text(encoding="utf-8").splitlines() if l.strip())
    }

    verified_path = Path("data/interim/track_a_verified_600.jsonl")
    assert verified_path.exists(), f"Missing {verified_path}"
    rows = [json.loads(l) for l in verified_path.read_text(encoding="utf-8").splitlines() if l.strip()]
    assert len(rows) == 600, f"Expected 600 rows, got {len(rows)}"

    seen_ids = set()
    for r in rows:
        sid = r["sample_id"]
        assert sid not in seen_ids, f"Duplicate sample_id {sid}"
        seen_ids.add(sid)
        ref = matrix[sid]
        for k in (
            "source_track", "is_fallacy", "fallacy_type", "matched_argument_scheme",
            "social_interaction", "topic", "role_relationship", "personality_trait", "is_gold_figure8_seed",
        ):
            assert r[k] == ref[k], f"Metadata mismatch {sid}.{k}"
        assert r["source_track"] == "track_a_grid" and r["is_fallacy"] is True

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

    assert Counter(r["fallacy_type"] for r in rows) == {
        f: 100 for f in ("Appeal to Emotion", "Faulty Generalization", "Ad Hominem", "Straw Man", "Red Herring", "False Dilemma")
    }
    assert Counter(r["social_interaction"] for r in rows) == {
        i: 120 for i in ("Exchange", "Cooperation", "Competition", "Conflict", "Accommodation")
    }
    assert len(Counter(r["topic"] for r in rows)) == 30
    assert all(c == 20 for c in Counter(r["topic"] for r in rows).values())
    assert all(c == 120 for c in Counter(r["role_relationship"] for r in rows).values())
    assert all(c == 75 for c in Counter(r["personality_trait"] for r in rows).values())
    assert sum(1 for r in rows if r["is_gold_figure8_seed"]) == 6

    # Grounding audit
    grounding_hits = check_grounding(rows)
    print(f"Grounding audit hits (4-char root check): {len(grounding_hits)}")
    for sid, words in grounding_hits[:15]:
        print(f"  Grounding check {sid}: {words}")

    # Jaccard < 0.70
    dialogues = [r["dialogue_bn"] for r in rows]
    max_j = 0.0
    for i in range(len(rows)):
        for j in range(i + 1, len(rows)):
            sim = jaccard(dialogues[i], dialogues[j])
            if sim > max_j:
                max_j = sim
            assert sim < 0.70, f"High Jaccard {sim:.3f} on {rows[i]['sample_id']} vs {rows[j]['sample_id']}"

    # Independent LaBSE check
    assert torch.cuda.is_available(), "CUDA unavailable"
    model = SentenceTransformer("sentence-transformers/LaBSE", device="cuda")
    texts = [f"{r['scene_description_bn']} {r['dialogue_bn']}" for r in rows]
    emb = model.encode(texts, batch_size=32, normalize_embeddings=True, show_progress_bar=False, convert_to_numpy=True)
    sim_mat = emb @ emb.T
    np.fill_diagonal(sim_mat, -1.0)
    upper_idx = np.triu_indices(len(rows), k=1)
    upper_sims = sim_mat[upper_idx]
    max_labse = float(upper_sims.max())
    assert max_labse < 0.85, f"LaBSE max_sim={max_labse:.4f} >= 0.85!"

    top3_idx = np.argsort(upper_sims)[-3:][::-1]
    print("\nPHASE 3 VERIFICATION PASSED!")
    print(f"Total rows: {len(rows)} | Max dialogue Jaccard: {max_j:.3f} | Max LaBSE cosine sim: {max_labse:.4f}")
    print("\n--- TOP-3 HIGHEST-SIMILARITY PAIRS ---")
    for rank, k_idx in enumerate(top3_idx, start=1):
        i, j = int(upper_idx[0][k_idx]), int(upper_idx[1][k_idx])
        print(f"[{rank}] cos_sim={upper_sims[k_idx]:.4f} | {rows[i]['sample_id']} vs {rows[j]['sample_id']}")
        print(f"  A: {rows[i]['scene_description_bn']} || {rows[i]['dialogue_bn']}")
        print(f"  B: {rows[j]['scene_description_bn']} || {rows[j]['dialogue_bn']}")

    # 10 random samples from Batches 4-6 (indices 300..599)
    rng = random.Random(SEED)
    print("\n--- 10 RANDOM SAMPLES FROM BATCHES 4-6 (seed=42) ---")
    for idx, s in enumerate(rng.sample(rows[300:], 10), start=1):
        print(f"\n[{idx}] {s['sample_id']} | {s['fallacy_type']} | {s['social_interaction']} | {s['topic']} | {s['role_relationship']} | {s['personality_trait']}")
        print(f"  Scene: {s['scene_description_bn']}")
        print(f"  Dialogue: {s['dialogue_bn']}")
        print(f"  Question: {s['closed_question_bn']}")
        print(f"  Analysis: {s['fallacy_analysis_bn']}")


if __name__ == "__main__":
    main()
