"""Phase 4: Merge Track B Batches 1-4 and run dual LaBSE deduplication (within Track B & vs Track A)."""

import json
from pathlib import Path

import pyarrow  # noqa: F401 - must precede torch on Windows
import numpy as np
import torch
from sentence_transformers import SentenceTransformer


def main() -> None:
    assert torch.cuda.is_available(), "CUDA must be available on Shejan for LaBSE!"

    track_a_path = Path("data/interim/track_a_verified_600.jsonl")
    assert track_a_path.exists(), f"Missing {track_a_path}"
    track_a = [json.loads(l) for l in track_a_path.read_text(encoding="utf-8").splitlines() if l.strip()]
    assert len(track_a) == 600

    track_b: list[dict] = []
    for b_idx in range(1, 5):
        p = Path(f"data/interim/track_b_batch_{b_idx:02d}.jsonl")
        assert p.exists(), f"Missing {p}"
        b_rows = [json.loads(l) for l in p.read_text(encoding="utf-8").splitlines() if l.strip()]
        assert len(b_rows) == 100, f"{p} has {len(b_rows)} rows"
        track_b.extend(b_rows)
    assert len(track_b) == 400

    # Apply any rewrites if present
    rewrites_path = Path("data/interim/phase4_rewrites.jsonl")
    rewrites = {}
    if rewrites_path.exists():
        for line in rewrites_path.read_text(encoding="utf-8").splitlines():
            if line.strip():
                obj = json.loads(line)
                rewrites[obj["sample_id"]] = obj
    rewritten_ids = []
    for r in track_b:
        sid = r["sample_id"]
        if sid in rewrites:
            for k in ("scene_description_bn", "dialogue_bn", "misguided_behavior_bn", "closed_question_bn", "fallacy_analysis_bn"):
                r[k] = rewrites[sid][k]
            rewritten_ids.append(sid)

    model = SentenceTransformer("sentence-transformers/LaBSE", device="cuda")
    texts_a = [f"{r['scene_description_bn']} {r['dialogue_bn']}" for r in track_a]
    texts_b = [f"{r['scene_description_bn']} {r['dialogue_bn']}" for r in track_b]

    emb_a = model.encode(texts_a, batch_size=32, normalize_embeddings=True, show_progress_bar=False, convert_to_numpy=True)
    emb_b = model.encode(texts_b, batch_size=32, normalize_embeddings=True, show_progress_bar=False, convert_to_numpy=True)

    # 1. Within Track B (400 x 400)
    sim_bb = emb_b @ emb_b.T
    np.fill_diagonal(sim_bb, -1.0)
    u_i, u_j = np.triu_indices(len(track_b), k=1)
    bb_sims = sim_bb[u_i, u_j]
    flagged_bb = [
        {"type": "within_b", "sample_id_i": track_b[int(u_i[k])]["sample_id"], "sample_id_j": track_b[int(u_j[k])]["sample_id"], "cos_sim": float(bb_sims[k])}
        for k in np.where(bb_sims >= 0.85)[0]
    ]

    # 2. Cross-track Track B vs Track A (400 x 600)
    sim_ba = emb_b @ emb_a.T
    b_idx_flat, a_idx_flat = np.where(sim_ba >= 0.85)
    flagged_ba = [
        {"type": "cross_ba", "sample_id_b": track_b[int(bi)]["sample_id"], "sample_id_a": track_a[int(ai)]["sample_id"], "cos_sim": float(sim_ba[bi, ai])}
        for bi, ai in zip(b_idx_flat, a_idx_flat)
    ]

    all_flagged = flagged_bb + flagged_ba
    flagged_path = Path("data/logs/phase4_labse_flagged.jsonl")
    flagged_path.parent.mkdir(parents=True, exist_ok=True)
    flagged_path.write_text(
        "\n".join(json.dumps(x, ensure_ascii=False) for x in all_flagged) + ("\n" if all_flagged else ""),
        encoding="utf-8",
    )

    top3_bb_idx = np.argsort(bb_sims)[-3:][::-1]
    top3_bb = [
        {"sample_id_i": track_b[int(u_i[k])]["sample_id"], "sample_id_j": track_b[int(u_j[k])]["sample_id"], "cos_sim": round(float(bb_sims[k]), 4)}
        for k in top3_bb_idx
    ]

    ba_flat_top = np.argsort(sim_ba.ravel())[-3:][::-1]
    top3_ba = []
    for flat_k in ba_flat_top:
        bi, ai = np.unravel_index(int(flat_k), sim_ba.shape)
        top3_ba.append({"sample_id_b": track_b[bi]["sample_id"], "sample_id_a": track_a[ai]["sample_id"], "cos_sim": round(float(sim_ba[bi, ai]), 4)})

    out_path = Path("data/interim/track_b_verified_400.jsonl")
    out_path.write_text("\n".join(json.dumps(r, ensure_ascii=False) for r in track_b) + "\n", encoding="utf-8")

    report = {
        "model": "sentence-transformers/LaBSE",
        "device": "cuda",
        "total_rows": len(track_b),
        "rewritten_ids": rewritten_ids,
        "within_b_flagged_count": len(flagged_bb),
        "cross_ba_flagged_count": len(flagged_ba),
        "within_b_max_sim": round(float(bb_sims.max()), 4),
        "within_b_mean_sim": round(float(bb_sims.mean()), 4),
        "cross_ba_max_sim": round(float(sim_ba.max()), 4),
        "cross_ba_mean_sim": round(float(sim_ba.mean()), 4),
        "top3_within_b": top3_bb,
        "top3_cross_ba": top3_ba,
    }
    report_path = Path("data/logs/phase4_dedup_report.json")
    report_path.write_text(json.dumps(report, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(json.dumps(report, indent=2, ensure_ascii=False))
    if all_flagged:
        raise RuntimeError(f"Found {len(all_flagged)} pairs with LaBSE cos_sim >= 0.85! See {flagged_path}")


if __name__ == "__main__":
    main()
