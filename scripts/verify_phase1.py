"""Phase 1 Verification Gate: Audit counts, marginals, uniqueness, schema, and determinism."""

import hashlib
import json
import subprocess
import sys
from collections import Counter
from pathlib import Path

EXPECTED_FALLACIES = {
    "Appeal to Emotion",
    "Faulty Generalization",
    "Ad Hominem",
    "Straw Man",
    "Red Herring",
    "False Dilemma",
}

EXPECTED_INTERACTIONS = {
    "Exchange",
    "Cooperation",
    "Competition",
    "Conflict",
    "Accommodation",
}

EXPECTED_TOPICS = {
    "Economic transactions",
    "Cross-cultural exchange",
    "Resource exchange",
    "Social mutual aid",
    "Personal relationships",
    "Information sharing",
    "Business alliance",
    "Scientific research cooperation",
    "Humanities collaboration",
    "Emergency collaboration",
    "Team projects",
    "Environmental protection",
    "Sports competition",
    "Business competition",
    "Entertainment contest",
    "Academic competition",
    "Skills competition",
    "Political campaign",
    "Family and personal relationships",
    "Personal growth and development",
    "Environment and resources",
    "Religion and culture",
    "Media and public opinion",
    "Labor-management conflict",
    "Work arrangement adjustments",
    "Business negotiation",
    "Environment and development",
    "Family life arrangements",
    "Culture and belief",
    "Dispute resolution",
}

EXPECTED_ROLES = {
    "Family",
    "Friend",
    "Stranger",
    "Hierarchical_high",
    "Hierarchical_low",
}

EXPECTED_TRAITS = {
    "Rational",
    "Emotional",
    "Open-minded",
    "Conservative",
    "Critical",
    "Submissive",
    "Confident",
    "Insecure",
}

REQUIRED_KEYS = {
    "sample_id",
    "source_track",
    "is_fallacy",
    "fallacy_type",
    "matched_argument_scheme",
    "social_interaction",
    "topic",
    "role_relationship",
    "personality_trait",
    "is_gold_figure8_seed",
}


def sha256_file(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def main() -> None:
    matrix_path = Path("data/interim/scenario_matrix_1k.jsonl")
    assert matrix_path.exists(), f"Missing {matrix_path}"

    first_hash = sha256_file(matrix_path)
    subprocess.run([sys.executable, "scripts/01_build_matrix.py"], check=True)
    second_hash = sha256_file(matrix_path)
    assert first_hash == second_hash, "Determinism check failed: file hash changed on re-run!"

    rows = [json.loads(line) for line in matrix_path.read_text(encoding="utf-8").splitlines() if line.strip()]
    assert len(rows) == 1000, f"Expected 1000 rows, got {len(rows)}"

    # Schema & value checks
    sample_ids = set()
    tuples_seen = set()
    for i, r in enumerate(rows, start=1):
        assert set(r.keys()) == REQUIRED_KEYS, f"Schema mismatch at row {i}: {set(r.keys())}"
        assert r["sample_id"] == f"bn_isf_{i:04d}", f"Bad sample_id at row {i}: {r['sample_id']}"
        assert r["sample_id"] not in sample_ids
        sample_ids.add(r["sample_id"])

        assert r["social_interaction"] in EXPECTED_INTERACTIONS
        assert r["topic"] in EXPECTED_TOPICS
        assert r["role_relationship"] in EXPECTED_ROLES
        assert r["personality_trait"] in EXPECTED_TRAITS

        if r["source_track"] in {"track_a_grid", "track_b_native"}:
            assert r["is_fallacy"] is True
            assert r["fallacy_type"] in EXPECTED_FALLACIES
            assert r["matched_argument_scheme"] is None
            scheme = r["fallacy_type"]
        elif r["source_track"] == "track_b_valid_control":
            assert r["is_fallacy"] is False
            assert r["fallacy_type"] == "None"
            assert r["matched_argument_scheme"] in EXPECTED_FALLACIES
            scheme = r["matched_argument_scheme"]
        else:
            raise AssertionError(f"Unknown source_track: {r['source_track']}")

        t = (scheme, r["social_interaction"], r["topic"], r["role_relationship"], r["personality_trait"])
        assert t not in tuples_seen, f"Duplicate 5-tuple at row {i}: {t}"
        tuples_seen.add(t)

    track_a = [r for r in rows if r["source_track"] == "track_a_grid"]
    track_b_nat = [r for r in rows if r["source_track"] == "track_b_native"]
    track_b_ctrl = [r for r in rows if r["source_track"] == "track_b_valid_control"]

    assert len(track_a) == 600, f"Track A count={len(track_a)}"
    assert len(track_b_nat) == 280, f"Track B native count={len(track_b_nat)}"
    assert len(track_b_ctrl) == 120, f"Track B controls count={len(track_b_ctrl)}"

    # Track A exact marginals
    assert Counter(r["fallacy_type"] for r in track_a) == {f: 100 for f in EXPECTED_FALLACIES}
    assert Counter(r["social_interaction"] for r in track_a) == {x: 120 for x in EXPECTED_INTERACTIONS}
    assert Counter(r["topic"] for r in track_a) == {t: 20 for t in EXPECTED_TOPICS}
    assert Counter(r["role_relationship"] for r in track_a) == {r: 120 for r in EXPECTED_ROLES}
    assert Counter(r["personality_trait"] for r in track_a) == {p: 75 for p in EXPECTED_TRAITS}
    seeds = [r for r in track_a if r["is_gold_figure8_seed"]]
    assert len(seeds) == 6
    assert {r["fallacy_type"] for r in seeds} == EXPECTED_FALLACIES

    # Track B Native exact marginals
    nat_f = Counter(r["fallacy_type"] for r in track_b_nat)
    assert set(nat_f.keys()) == EXPECTED_FALLACIES and all(46 <= v <= 47 for v in nat_f.values())
    assert Counter(r["social_interaction"] for r in track_b_nat) == {x: 56 for x in EXPECTED_INTERACTIONS}
    nat_t = Counter(r["topic"] for r in track_b_nat)
    assert set(nat_t.keys()) == EXPECTED_TOPICS and all(9 <= v <= 10 for v in nat_t.values())
    assert Counter(r["role_relationship"] for r in track_b_nat) == {r: 56 for r in EXPECTED_ROLES}
    assert Counter(r["personality_trait"] for r in track_b_nat) == {p: 35 for p in EXPECTED_TRAITS}

    # Track B Controls exact marginals
    assert Counter(r["matched_argument_scheme"] for r in track_b_ctrl) == {f: 20 for f in EXPECTED_FALLACIES}
    assert Counter(r["social_interaction"] for r in track_b_ctrl) == {x: 24 for x in EXPECTED_INTERACTIONS}
    assert Counter(r["topic"] for r in track_b_ctrl) == {t: 4 for t in EXPECTED_TOPICS}
    assert Counter(r["role_relationship"] for r in track_b_ctrl) == {r: 24 for r in EXPECTED_ROLES}
    assert Counter(r["personality_trait"] for r in track_b_ctrl) == {p: 15 for p in EXPECTED_TRAITS}

    # Combined totals
    assert Counter(r["social_interaction"] for r in rows) == {x: 200 for x in EXPECTED_INTERACTIONS}
    assert Counter(r["role_relationship"] for r in rows) == {r: 200 for r in EXPECTED_ROLES}
    assert Counter(r["personality_trait"] for r in rows) == {p: 125 for p in EXPECTED_TRAITS}

    print("PHASE 1 VERIFICATION PASSED!")
    print(f"SHA-256 (byte-identical across 2 runs): {second_hash}")
    print(f"Total rows: {len(rows)} | Unique 5-tuples: {len(tuples_seen)} | Figure 8 seeds: {len(seeds)}")


if __name__ == "__main__":
    main()
