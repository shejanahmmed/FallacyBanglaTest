"""Phase 4 Step 1: Partition 400 Track B rows into 4 balanced 100-row skeletons (seed=42)."""

import json
import random
from collections import Counter, defaultdict
from pathlib import Path

SEED = 42


def main() -> None:
    rng = random.Random(SEED)
    matrix_path = Path("data/interim/scenario_matrix_1k.jsonl")
    rows = [json.loads(l) for l in matrix_path.read_text(encoding="utf-8").splitlines() if l.strip()]

    native = [r for r in rows if r["source_track"] == "track_b_native"]
    controls = [r for r in rows if r["source_track"] == "track_b_valid_control"]
    assert len(native) == 280 and len(controls) == 120

    # Stratified round-robin split into 4 batches (70 native + 30 controls each)
    nat_by_f = defaultdict(list)
    for r in native:
        nat_by_f[r["fallacy_type"]].append(r)
    for k in nat_by_f:
        rng.shuffle(nat_by_f[k])

    ctrl_by_s = defaultdict(list)
    for r in controls:
        ctrl_by_s[r["matched_argument_scheme"]].append(r)
    for k in ctrl_by_s:
        rng.shuffle(ctrl_by_s[k])

    batches: list[list[dict]] = [[] for _ in range(4)]

    # Distribute native rows round-robin across 4 batches
    nat_flat = [r for f in sorted(nat_by_f) for r in nat_by_f[f]]
    for idx, r in enumerate(nat_flat):
        batches[idx % 4].append(r)

    # Distribute control rows round-robin across 4 batches (20 per scheme -> 5 per batch per scheme)
    ctrl_flat = [r for s in sorted(ctrl_by_s) for r in ctrl_by_s[s]]
    for idx, r in enumerate(ctrl_flat):
        batches[idx % 4].append(r)

    for b_idx, batch in enumerate(batches, start=1):
        assert len(batch) == 100
        assert sum(1 for r in batch if r["source_track"] == "track_b_native") == 70
        assert sum(1 for r in batch if r["source_track"] == "track_b_valid_control") == 30
        rng.shuffle(batch)
        out_path = Path(f"data/interim/track_b_skeleton_batch_{b_idx:02d}.jsonl")
        out_path.write_text(
            "\n".join(json.dumps(r, ensure_ascii=False) for r in batch) + "\n",
            encoding="utf-8",
        )

    print("Partitioned 400 Track B rows into 4 balanced 100-row skeletons (70 native + 30 valid controls each).")


if __name__ == "__main__":
    main()
