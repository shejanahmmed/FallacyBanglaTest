"""Phase 2 Step 1: Partition 600 Track A rows into 6 balanced 100-row skeletons (seed=42)."""

import json
import random
from collections import Counter, defaultdict
from pathlib import Path

SEED = 42
FALLACY_TYPES = [
    "Appeal to Emotion",
    "Faulty Generalization",
    "Ad Hominem",
    "Straw Man",
    "Red Herring",
    "False Dilemma",
]
INTERACTIONS = ["Exchange", "Cooperation", "Competition", "Conflict", "Accommodation"]


def main() -> None:
    rng = random.Random(SEED)
    matrix_path = Path("data/interim/scenario_matrix_1k.jsonl")
    rows = [json.loads(l) for l in matrix_path.read_text(encoding="utf-8").splitlines() if l.strip()]
    track_a = [r for r in rows if r["source_track"] == "track_a_grid"]
    assert len(track_a) == 600

    seeds = [r for r in track_a if r["is_gold_figure8_seed"]]
    non_seeds = [r for r in track_a if not r["is_gold_figure8_seed"]]
    assert len(seeds) == 6

    # Group non_seeds by (fallacy_type, social_interaction)
    # Each of the 30 cells has 20 rows total (19 if a seed is in that cell).
    cells: dict[tuple[str, str], list[dict]] = defaultdict(list)
    for r in non_seeds:
        cells[(r["fallacy_type"], r["social_interaction"])].append(r)
    for k in cells:
        rng.shuffle(cells[k])

    # Target per batch (6 batches x 100 = 600):
    # - 20 per social_interaction (4 per fallacy in 2 cells? Wait: 6 fallacies -> 20/6 = 3*6+2)
    #   Specifically, across 6 batches, each (fallacy, interaction) cell has 20 items:
    #   Distribute 20 items across 6 batches as [4, 4, 3, 3, 3, 3] (or shifted per fallacy/interaction)
    #   so each batch has 16-17 per fallacy and 20 per interaction, and Batches 1-3 have 50 per fallacy & 60 per interaction!
    batches: list[list[dict]] = [[] for _ in range(6)]

    # Place all 6 Figure 8 seeds into Batch 0 (Batch 1)
    seed_cell_counts = Counter((s["fallacy_type"], s["social_interaction"]) for s in seeds)
    for s in seeds:
        batches[0].append(s)

    # For each (fallacy, interaction) cell (20 total), allocate across 6 batches:
    # Base = 3 per batch (18), plus 2 extra slots distributed to 2 batches.
    # To make every batch sum to 20 per interaction and 16-17 per fallacy, AND batches 0..2 sum to 50 per fallacy:
    # Let's assign the +1 extra slots cleanly:
    # For each interaction j (0..4), we need 6 fallacies to sum to 20 in each batch:
    # 3*6 = 18, so 2 fallacies get 4 in each batch (total 12 extra slots across 6 batches -> each fallacy gets +2 extra slots across the 6 batches!).
    # Wait: if each fallacy gets +2 extra slots per interaction, across 5 interactions each fallacy gets +10 extra slots across 6 batches -> 100 total (16 or 17 per batch).
    # Let's construct a 6x6 Latin-like extra pattern per interaction:
    # In interaction j, batch b gets +1 for fallacies {(b + j) % 6, (b + j + 3) % 6}.
    # Check:
    # - Per batch b, interaction j: sum = 6*3 + 2 = 20!
    # - Per fallacy f, interaction j: across b=0..5, (b+j)%6 hits f once and (b+j+3)%6 hits f once => 6*3 + 2 = 20!
    # - Per batch b across all 5 interactions: each fallacy gets 5*3 + extras.
    #   Since j=0..4, for batch b, extra count for fallacy f is how many j in 0..4 satisfy f in {(b+j)%6, (b+j+3)%6}.
    #   Across 5 interactions, each fallacy is hit either 1 or 2 times in a batch => 15+1=16 or 15+2=17!
    # - Across Batches 0..2 (first 3 batches), for each (f, j), b in {0,1,2} hits either f once in (b+j)%6 OR once in (b+j+3)%6 => EXACTLY 1 extra per (f, j) in Batches 0..2!
    #   Wait: 3*3 + 1 = 10 per (f, j) in Batches 0..2 => 10 * 5 = 50 per fallacy in Batches 0..2!
    for j, inter in enumerate(INTERACTIONS):
        for f_idx, f in enumerate(FALLACY_TYPES):
            target_counts = []
            for b in range(6):
                extra = 1 if f_idx in {(b + j) % 6, (b + j + 3) % 6} else 0
                target_counts.append(3 + extra)
            # Subtract seed already placed in batch 0
            in_batch0 = seed_cell_counts[(f, inter)]
            target_counts[0] -= in_batch0
            assert sum(target_counts) == len(cells[(f, inter)]), (f, inter, target_counts, len(cells[(f, inter)]))
            for b in range(6):
                for _ in range(target_counts[b]):
                    batches[b].append(cells[(f, inter)].pop())

    for b_idx, batch in enumerate(batches, start=1):
        assert len(batch) == 100, f"Batch {b_idx} has {len(batch)} rows"
        f_counts = Counter(r["fallacy_type"] for r in batch)
        i_counts = Counter(r["social_interaction"] for r in batch)
        assert all(16 <= c <= 17 for c in f_counts.values()), f"Batch {b_idx} fallacy skew: {f_counts}"
        assert all(c == 20 for c in i_counts.values()), f"Batch {b_idx} interaction skew: {i_counts}"

        # Keep seeds first in batch 1, shuffle the rest deterministically
        if b_idx == 1:
            b_seeds = [r for r in batch if r["is_gold_figure8_seed"]]
            b_rest = [r for r in batch if not r["is_gold_figure8_seed"]]
            rng.shuffle(b_rest)
            batch_sorted = b_seeds + b_rest
        else:
            batch_sorted = list(batch)
            rng.shuffle(batch_sorted)

        out_path = Path(f"data/interim/track_a_skeleton_batch_{b_idx:02d}.jsonl")
        with out_path.open("w", encoding="utf-8", newline="\n") as fh:
            for r in batch_sorted:
                fh.write(json.dumps(r, ensure_ascii=False) + "\n")

    # Verify Batches 1-3 combined have exact 50 per fallacy and 60 per interaction
    b13 = batches[0] + batches[1] + batches[2]
    assert Counter(r["fallacy_type"] for r in b13) == {f: 50 for f in FALLACY_TYPES}
    assert Counter(r["social_interaction"] for r in b13) == {i: 60 for i in INTERACTIONS}
    print("Partitioned 600 Track A rows into 6 balanced 100-row skeletons (Batches 1-3: 50/fallacy, 60/interaction).")


if __name__ == "__main__":
    main()
