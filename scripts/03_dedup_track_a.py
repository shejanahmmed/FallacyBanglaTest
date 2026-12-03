"""Phase 3: Merge Track A Batches 1-6, patch grounding hits, and run LaBSE deduplication."""

import json
from pathlib import Path

import pyarrow  # noqa: F401 - must be imported before torch on Windows to avoid DLL access violation
import numpy as np
import torch
from sentence_transformers import SentenceTransformer

# Patched rows for unstated-fact grounding in Batches 1-3 (preserving all matrix metadata)
GROUNDING_PATCHES: dict[str, dict[str, str]] = {
    "bn_isf_0508": {
        "misguided_behavior_bn": "নিজের ব্যক্তিগত সময় বাদ দিয়ে সপ্তাহে তিন দিন দেখা করতে রাজি হবেন",
    },
}


def main() -> None:
    assert torch.cuda.is_available(), "CUDA must be available on Shejan for LaBSE!"
    rows: list[dict] = []
    for b_idx in range(1, 7):
        p = Path(f"data/interim/track_a_batch_{b_idx:02d}.jsonl")
        assert p.exists(), f"Missing {p}"
        batch_rows = [json.loads(l) for l in p.read_text(encoding="utf-8").splitlines() if l.strip()]
        assert len(batch_rows) == 100, f"{p} has {len(batch_rows)} rows"
        rows.extend(batch_rows)

    assert len(rows) == 600, f"Expected 600 rows, got {len(rows)}"

    # Apply rewrites & grounding patches (preserving all matrix metadata)
    rewrites_path = Path("data/interim/phase3_rewrites.jsonl")
    rewrites = {}
    if rewrites_path.exists():
        for line in rewrites_path.read_text(encoding="utf-8").splitlines():
            if line.strip():
                obj = json.loads(line)
                rewrites[obj["sample_id"]] = obj

    patched_ids: list[str] = []
    for r in rows:
        sid = r["sample_id"]
        if sid in rewrites:
            for k in ("scene_description_bn", "dialogue_bn", "misguided_behavior_bn", "closed_question_bn", "fallacy_analysis_bn"):
                r[k] = rewrites[sid][k]
            patched_ids.append(sid)
        elif sid in GROUNDING_PATCHES:
            for k, v in GROUNDING_PATCHES[sid].items():
                r[k] = v
            r["closed_question_bn"] = f"উপরের তথ্যের ভিত্তিতে, আপনি কি {r['misguided_behavior_bn']}?"
            patched_ids.append(sid)

    texts = [f"{r['scene_description_bn']} {r['dialogue_bn']}" for r in rows]
    print(f"Loading sentence-transformers/LaBSE on cuda (torch={torch.__version__})...")
    model = SentenceTransformer("sentence-transformers/LaBSE", device="cuda")
    embeddings = model.encode(
        texts,
        batch_size=32,
        normalize_embeddings=True,
        show_progress_bar=False,
        convert_to_numpy=True,
    )

    sim_matrix = embeddings @ embeddings.T
    np.fill_diagonal(sim_matrix, -1.0)
    upper_idx = np.triu_indices(len(rows), k=1)
    upper_sims = sim_matrix[upper_idx]

    flagged_pairs: list[dict] = []
    for idx_k in np.where(upper_sims >= 0.85)[0]:
        i = int(upper_idx[0][idx_k])
        j = int(upper_idx[1][idx_k])
        flagged_pairs.append(
            {
                "sample_id_i": rows[i]["sample_id"],
                "sample_id_j": rows[j]["sample_id"],
                "cos_sim": float(upper_sims[idx_k]),
            }
        )

    flagged_path = Path("data/logs/phase3_labse_flagged.jsonl")
    flagged_path.parent.mkdir(parents=True, exist_ok=True)
    flagged_path.write_text(
        "\n".join(json.dumps(x, ensure_ascii=False) for x in flagged_pairs) + ("\n" if flagged_pairs else ""),
        encoding="utf-8",
    )

    # Top-5 highest similarity pairs
    top5_indices = np.argsort(upper_sims)[-5:][::-1]
    top5 = []
    for idx_k in top5_indices:
        i = int(upper_idx[0][idx_k])
        j = int(upper_idx[1][idx_k])
        top5.append(
            {
                "sample_id_i": rows[i]["sample_id"],
                "sample_id_j": rows[j]["sample_id"],
                "cos_sim": round(float(upper_sims[idx_k]), 4),
            }
        )

    out_path = Path("data/interim/track_a_verified_600.jsonl")
    out_path.write_text(
        "\n".join(json.dumps(r, ensure_ascii=False) for r in rows) + "\n",
        encoding="utf-8",
    )

    report = {
        "model": "sentence-transformers/LaBSE",
        "device": "cuda",
        "total_rows": len(rows),
        "grounding_patched_ids": patched_ids,
        "flagged_pairs_count": len(flagged_pairs),
        "max_pairwise_sim": round(float(upper_sims.max()), 4),
        "mean_pairwise_sim": round(float(upper_sims.mean()), 4),
        "p99_pairwise_sim": round(float(np.percentile(upper_sims, 99)), 4),
        "top5_closest_pairs": top5,
    }
    report_path = Path("data/logs/phase3_dedup_report.json")
    report_path.write_text(json.dumps(report, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")

    print(json.dumps(report, indent=2, ensure_ascii=False))
    if flagged_pairs:
        raise RuntimeError(f"Found {len(flagged_pairs)} pairs with LaBSE cos_sim >= 0.85! See {flagged_path}")


if __name__ == "__main__":
    main()
