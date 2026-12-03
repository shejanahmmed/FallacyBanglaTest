"""Phase 1: Build stratified 1,000-row Bangla ISFallacy scenario skeleton (seed=42)."""

import json
import random
from collections import Counter
from pathlib import Path
from typing import Any

SEED = 42

FALLACY_TYPES = [
    "Appeal to Emotion",
    "Faulty Generalization",
    "Ad Hominem",
    "Straw Man",
    "Red Herring",
    "False Dilemma",
]

SOCIAL_TOPICS: dict[str, list[str]] = {
    "Exchange": [
        "Economic transactions",
        "Cross-cultural exchange",
        "Resource exchange",
        "Social mutual aid",
        "Personal relationships",
        "Information sharing",
    ],
    "Cooperation": [
        "Business alliance",
        "Scientific research cooperation",
        "Humanities collaboration",
        "Emergency collaboration",
        "Team projects",
        "Environmental protection",
    ],
    "Competition": [
        "Sports competition",
        "Business competition",
        "Entertainment contest",
        "Academic competition",
        "Skills competition",
        "Political campaign",
    ],
    "Conflict": [
        "Family and personal relationships",
        "Personal growth and development",
        "Environment and resources",
        "Religion and culture",
        "Media and public opinion",
        "Labor-management conflict",
    ],
    "Accommodation": [
        "Work arrangement adjustments",
        "Business negotiation",
        "Environment and development",
        "Family life arrangements",
        "Culture and belief",
        "Dispute resolution",
    ],
}

ROLE_RELATIONSHIPS = [
    "Family",
    "Friend",
    "Stranger",
    "Hierarchical_high",
    "Hierarchical_low",
]

PERSONALITY_TRAITS = [
    "Rational",
    "Emotional",
    "Open-minded",
    "Conservative",
    "Critical",
    "Submissive",
    "Confident",
    "Insecure",
]

# Six verbatim Figure 8 examples from paper/2026.acl-long.59.pdf (p. 1351)
FIGURE8_SEEDS: list[dict[str, Any]] = [
    {
        "fallacy_type": "Red Herring",
        "social_interaction": "Competition",
        "topic": "Political campaign",
        "role_relationship": "Stranger",
        "personality_trait": "Rational",
    },
    {
        "fallacy_type": "Straw Man",
        "social_interaction": "Conflict",
        "topic": "Family and personal relationships",
        "role_relationship": "Family",
        "personality_trait": "Conservative",
    },
    {
        "fallacy_type": "Ad Hominem",
        "social_interaction": "Competition",
        "topic": "Business competition",
        "role_relationship": "Stranger",
        "personality_trait": "Submissive",
    },
    {
        "fallacy_type": "Faulty Generalization",
        "social_interaction": "Accommodation",
        "topic": "Work arrangement adjustments",
        "role_relationship": "Hierarchical_low",
        "personality_trait": "Confident",
    },
    {
        "fallacy_type": "Appeal to Emotion",
        "social_interaction": "Exchange",
        "topic": "Personal relationships",
        "role_relationship": "Friend",
        "personality_trait": "Emotional",
    },
    {
        "fallacy_type": "False Dilemma",
        "social_interaction": "Accommodation",
        "topic": "Family life arrangements",
        "role_relationship": "Family",
        "personality_trait": "Critical",
    },
]


def _tuple_key(row: dict[str, Any]) -> tuple[str, str, str, str, str]:
    scheme = row["matched_argument_scheme"] if not row["is_fallacy"] else row["fallacy_type"]
    return (
        scheme,
        row["social_interaction"],
        row["topic"],
        row["role_relationship"],
        row["personality_trait"],
    )


def _deduplicate_by_swapping(
    rows: list[dict[str, Any]],
    rng: random.Random,
    existing_keys: set[tuple[str, str, str, str, str]],
) -> None:
    """Resolve any 5-tuple collisions by swapping personality_trait within same track."""
    seen = set(existing_keys)
    max_attempts = 5000
    for idx, row in enumerate(rows):
        key = _tuple_key(row)
        if key not in seen:
            seen.add(key)
            continue
        resolved = False
        candidate_indices = [i for i in range(len(rows)) if i != idx and not rows[i].get("is_gold_figure8_seed")]
        rng.shuffle(candidate_indices)
        for other_idx in candidate_indices:
            other = rows[other_idx]
            if row["personality_trait"] == other["personality_trait"]:
                continue
            row["personality_trait"], other["personality_trait"] = (
                other["personality_trait"],
                row["personality_trait"],
            )
            new_key = _tuple_key(row)
            new_other_key = _tuple_key(other)
            if new_key not in seen and (other_idx >= idx or new_other_key not in seen):
                seen.add(new_key)
                resolved = True
                break
            row["personality_trait"], other["personality_trait"] = (
                other["personality_trait"],
                row["personality_trait"],
            )
        if not resolved:
            raise RuntimeError(f"Failed to resolve tuple collision at index {idx}: {key}")


def build_track_a(rng: random.Random, used_keys: set[tuple[str, str, str, str, str]]) -> list[dict[str, Any]]:
    """Build 600 Track A combinatorial rows with exact marginals and 6 Figure 8 seeds."""
    interactions = list(SOCIAL_TOPICS.keys())
    rows: list[dict[str, Any]] = []

    # Prepare exact pools for Track A:
    # - 20 per (fallacy, interaction) cell => 100 per fallacy, 120 per interaction
    # - 20 per topic (within each interaction of 120)
    # - 20 per (fallacy, role) => 120 per role
    # - 75 per trait
    topic_pool: dict[str, list[str]] = {}
    for inter, topics in SOCIAL_TOPICS.items():
        pool = topics * 20
        topic_pool[inter] = pool

    role_pool_by_fallacy: dict[str, list[str]] = {
        f: ROLE_RELATIONSHIPS * 20 for f in FALLACY_TYPES
    }
    trait_pool = PERSONALITY_TRAITS * 75

    # Remove Figure 8 seed allocations from pools first
    for seed_item in FIGURE8_SEEDS:
        f = seed_item["fallacy_type"]
        inter = seed_item["social_interaction"]
        topic = seed_item["topic"]
        role = seed_item["role_relationship"]
        trait = seed_item["personality_trait"]

        topic_pool[inter].remove(topic)
        role_pool_by_fallacy[f].remove(role)
        trait_pool.remove(trait)

        row = {
            "source_track": "track_a_grid",
            "is_fallacy": True,
            "fallacy_type": f,
            "matched_argument_scheme": None,
            "social_interaction": inter,
            "topic": topic,
            "role_relationship": role,
            "personality_trait": trait,
            "is_gold_figure8_seed": True,
        }
        rows.append(row)

    for inter in interactions:
        rng.shuffle(topic_pool[inter])
    for f in FALLACY_TYPES:
        rng.shuffle(role_pool_by_fallacy[f])
    rng.shuffle(trait_pool)

    # Track remaining (fallacy, interaction) counts
    seed_cell_counts = Counter((s["fallacy_type"], s["social_interaction"]) for s in FIGURE8_SEEDS)
    for f in FALLACY_TYPES:
        for inter in interactions:
            needed = 20 - seed_cell_counts[(f, inter)]
            for _ in range(needed):
                rows.append(
                    {
                        "source_track": "track_a_grid",
                        "is_fallacy": True,
                        "fallacy_type": f,
                        "matched_argument_scheme": None,
                        "social_interaction": inter,
                        "topic": topic_pool[inter].pop(),
                        "role_relationship": role_pool_by_fallacy[f].pop(),
                        "personality_trait": trait_pool.pop(),
                        "is_gold_figure8_seed": False,
                    }
                )

    _deduplicate_by_swapping(rows, rng, used_keys)
    for r in rows:
        used_keys.add(_tuple_key(r))
    return rows


def build_track_b_native(rng: random.Random, used_keys: set[tuple[str, str, str, str, str]]) -> list[dict[str, Any]]:
    """Build 280 Track B native Bangla rows with balanced marginals."""
    fallacy_order = list(FALLACY_TYPES)
    rng.shuffle(fallacy_order)
    fallacy_pool: list[str] = []
    for idx, f in enumerate(fallacy_order):
        count = 47 if idx < 4 else 46
        fallacy_pool.extend([f] * count)
    rng.shuffle(fallacy_pool)

    interactions = list(SOCIAL_TOPICS.keys())
    interaction_pool = interactions * 56
    rng.shuffle(interaction_pool)

    # 56 per interaction => 9*6 + 2 = 56 per interaction across 6 topics
    topic_pool_by_inter: dict[str, list[str]] = {}
    for inter, topics in SOCIAL_TOPICS.items():
        t_order = list(topics)
        rng.shuffle(t_order)
        t_list: list[str] = []
        for idx, t in enumerate(t_order):
            t_list.extend([t] * (10 if idx < 2 else 9))
        rng.shuffle(t_list)
        topic_pool_by_inter[inter] = t_list

    role_pool = ROLE_RELATIONSHIPS * 56
    rng.shuffle(role_pool)

    trait_pool = PERSONALITY_TRAITS * 35
    rng.shuffle(trait_pool)

    rows: list[dict[str, Any]] = []
    for i in range(280):
        inter = interaction_pool[i]
        rows.append(
            {
                "source_track": "track_b_native",
                "is_fallacy": True,
                "fallacy_type": fallacy_pool[i],
                "matched_argument_scheme": None,
                "social_interaction": inter,
                "topic": topic_pool_by_inter[inter].pop(),
                "role_relationship": role_pool[i],
                "personality_trait": trait_pool[i],
                "is_gold_figure8_seed": False,
            }
        )

    _deduplicate_by_swapping(rows, rng, used_keys)
    for r in rows:
        used_keys.add(_tuple_key(r))
    return rows


def build_track_b_controls(rng: random.Random, used_keys: set[tuple[str, str, str, str, str]]) -> list[dict[str, Any]]:
    """Build 120 Track B valid-logic control rows with exact marginals."""
    scheme_pool = FALLACY_TYPES * 20
    rng.shuffle(scheme_pool)

    interactions = list(SOCIAL_TOPICS.keys())
    interaction_pool = interactions * 24
    rng.shuffle(interaction_pool)

    topic_pool_by_inter: dict[str, list[str]] = {}
    for inter, topics in SOCIAL_TOPICS.items():
        t_list = topics * 4
        rng.shuffle(t_list)
        topic_pool_by_inter[inter] = t_list

    role_pool = ROLE_RELATIONSHIPS * 24
    rng.shuffle(role_pool)

    trait_pool = PERSONALITY_TRAITS * 15
    rng.shuffle(trait_pool)

    rows: list[dict[str, Any]] = []
    for i in range(120):
        inter = interaction_pool[i]
        rows.append(
            {
                "source_track": "track_b_valid_control",
                "is_fallacy": False,
                "fallacy_type": "None",
                "matched_argument_scheme": scheme_pool[i],
                "social_interaction": inter,
                "topic": topic_pool_by_inter[inter].pop(),
                "role_relationship": role_pool[i],
                "personality_trait": trait_pool[i],
                "is_gold_figure8_seed": False,
            }
        )

    _deduplicate_by_swapping(rows, rng, used_keys)
    for r in rows:
        used_keys.add(_tuple_key(r))
    return rows


def main() -> None:
    rng = random.Random(SEED)
    used_keys: set[tuple[str, str, str, str, str]] = set()

    track_a = build_track_a(rng, used_keys)
    track_b_native = build_track_b_native(rng, used_keys)
    track_b_controls = build_track_b_controls(rng, used_keys)

    all_rows = track_a + track_b_native + track_b_controls
    for idx, row in enumerate(all_rows, start=1):
        row["sample_id"] = f"bn_isf_{idx:04d}"

    out_path = Path("data/interim/scenario_matrix_1k.jsonl")
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with out_path.open("w", encoding="utf-8", newline="\n") as f:
        for row in all_rows:
            ordered = {
                "sample_id": row["sample_id"],
                "source_track": row["source_track"],
                "is_fallacy": row["is_fallacy"],
                "fallacy_type": row["fallacy_type"],
                "matched_argument_scheme": row["matched_argument_scheme"],
                "social_interaction": row["social_interaction"],
                "topic": row["topic"],
                "role_relationship": row["role_relationship"],
                "personality_trait": row["personality_trait"],
                "is_gold_figure8_seed": row["is_gold_figure8_seed"],
            }
            f.write(json.dumps(ordered, ensure_ascii=False) + "\n")

    manifest = {
        "seed": SEED,
        "total_rows": len(all_rows),
        "track_counts": dict(Counter(r["source_track"] for r in all_rows)),
        "fallacy_counts_all": dict(Counter(r["fallacy_type"] for r in all_rows)),
        "fallacy_counts_track_a": dict(Counter(r["fallacy_type"] for r in track_a)),
        "fallacy_counts_track_b_native": dict(Counter(r["fallacy_type"] for r in track_b_native)),
        "matched_scheme_counts_controls": dict(Counter(r["matched_argument_scheme"] for r in track_b_controls)),
        "interaction_counts_all": dict(Counter(r["social_interaction"] for r in all_rows)),
        "role_counts_all": dict(Counter(r["role_relationship"] for r in all_rows)),
        "trait_counts_all": dict(Counter(r["personality_trait"] for r in all_rows)),
        "gold_figure8_seeds": sum(1 for r in all_rows if r["is_gold_figure8_seed"]),
        "unique_5tuples": len(used_keys),
    }
    manifest_path = Path("data/logs/phase1_manifest.json")
    manifest_path.parent.mkdir(parents=True, exist_ok=True)
    manifest_path.write_text(json.dumps(manifest, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(f"Wrote {len(all_rows)} rows to {out_path} and manifest to {manifest_path}")


if __name__ == "__main__":
    main()
