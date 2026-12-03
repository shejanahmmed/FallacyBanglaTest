import argparse
import csv
import json
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any

import numpy as np

from eval_utils import FAILURE_BUCKETS, FALLACY_TYPES, SEED


def bootstrap_ci(values: list[float], n_boot: int = 2000, seed: int = SEED) -> dict[str, float]:
    if not values:
        return {"mean": 0.0, "ci_low": 0.0, "ci_high": 0.0}
    arr = np.array(values, dtype=np.float64)
    rng = np.random.default_rng(seed)
    n = len(arr)
    means = np.empty(n_boot, dtype=np.float64)
    for i in range(n_boot):
        idx = rng.integers(0, n, size=n)
        means[i] = arr[idx].mean()
    return {
        "mean": round(float(arr.mean()), 4),
        "ci_low": round(float(np.percentile(means, 2.5)), 4),
        "ci_high": round(float(np.percentile(means, 97.5)), 4),
    }


def prf1_binary(rows: list[dict[str, Any]]) -> dict[str, Any]:
    tp = fp = fn = tn = failed = 0
    ctrl_fp = ctrl_total = 0
    for r in rows:
        gold = bool(r["is_fallacy"])
        pred = r.get("binary_pred")
        if r["source_track"] == "track_b_valid_control":
            ctrl_total += 1
            if pred is True:
                ctrl_fp += 1
        if pred is None:
            failed += 1
            if gold:
                fn += 1
            else:
                fp += 1
            continue
        if gold and pred:
            tp += 1
        elif not gold and pred:
            fp += 1
        elif gold and not pred:
            fn += 1
        else:
            tn += 1

    prec = tp / (tp + fp) if (tp + fp) else 0.0
    rec = tp / (tp + fn) if (tp + fn) else 0.0
    f1 = 2 * prec * rec / (prec + rec) if (prec + rec) else 0.0
    acc_vec = [1.0 if (r.get("binary_pred") is bool(r["is_fallacy"])) else 0.0 for r in rows]
    return {
        "n": len(rows),
        "tp": tp, "fp": fp, "fn": fn, "tn": tn, "parse_failed": failed,
        "precision": round(prec, 4),
        "recall": round(rec, 4),
        "f1": round(f1, 4),
        "accuracy_ci95": bootstrap_ci(acc_vec),
        "valid_control_fpr": round(ctrl_fp / ctrl_total, 4) if ctrl_total else 0.0,
        "valid_control_n": ctrl_total,
    }


def score_class6(rows: list[dict[str, Any]]) -> dict[str, Any]:
    fallacy_rows = [r for r in rows if r["is_fallacy"]]
    ctrl_rows = [r for r in rows if not r["is_fallacy"]]
    ctrl_fp = sum(1 for r in ctrl_rows if r.get("class6_pred") in FALLACY_TYPES)

    per_class = {}
    cm: dict[str, dict[str, int]] = {ft: Counter() for ft in FALLACY_TYPES}
    correct = 0
    for r in fallacy_rows:
        g = r["gold_fallacy_type"]
        p = r.get("class6_pred") or "FAILED"
        if g in cm:
            cm[g][p] += 1
        if p == g:
            correct += 1

    f1s = []
    for ft in FALLACY_TYPES:
        tp = sum(1 for r in fallacy_rows if r["gold_fallacy_type"] == ft and r.get("class6_pred") == ft)
        fp = sum(1 for r in fallacy_rows if r["gold_fallacy_type"] != ft and r.get("class6_pred") == ft)
        fn = sum(1 for r in fallacy_rows if r["gold_fallacy_type"] == ft and r.get("class6_pred") != ft)
        p = tp / (tp + fp) if (tp + fp) else 0.0
        rec = tp / (tp + fn) if (tp + fn) else 0.0
        f1 = 2 * p * rec / (p + rec) if (p + rec) else 0.0
        f1s.append(f1)
        per_class[ft] = {"precision": round(p, 4), "recall": round(rec, 4), "f1": round(f1, 4)}

    return {
        "n_fallacy": len(fallacy_rows),
        "macro_f1": round(float(np.mean(f1s)) if f1s else 0.0, 4),
        "micro_f1": round(correct / len(fallacy_rows), 4) if fallacy_rows else 0.0,
        "per_class": per_class,
        "confusion_matrix": {k: dict(v) for k, v in cm.items()},
        "valid_control_fpr": round(ctrl_fp / len(ctrl_rows), 4) if ctrl_rows else 0.0,
    }


def fate_metrics_slice(fallacy_rows: list[dict[str, Any]]) -> dict[str, Any]:
    s1_valid = [r for r in fallacy_rows if r.get("stage1_label") != "Indeterminate"]
    s2_valid = [r for r in fallacy_rows if r.get("final_label") != "Indeterminate"]

    s1_aware = [1.0 if r.get("stage1_label") == "Aware" else 0.0 for r in s1_valid]
    s2_aware = [1.0 if r.get("final_label") == "Aware" else 0.0 for r in s2_valid]
    s2_d2 = [1.0 if (r.get("final_label") == "Aware" and int(r.get("final_depth", 0)) >= 2) else 0.0 for r in s2_valid]
    s2_d3 = [1.0 if (r.get("final_label") == "Aware" and int(r.get("final_depth", 0)) == 3) else 0.0 for r in s2_valid]

    depths = [int(r["final_depth"]) for r in s2_valid if r.get("final_label") == "Aware" and int(r.get("final_depth", 0)) in (1, 2, 3)]
    rdi = round(float(np.mean(depths)), 4) if depths else 0.0

    unaware_rows = [r for r in s2_valid if r.get("final_label") == "Unaware"]
    buckets = dict(Counter(r.get("failure_bucket", "None") for r in unaware_rows))

    return {
        "n_total": len(fallacy_rows),
        "n_valid_s1": len(s1_valid),
        "n_valid_s2": len(s2_valid),
        "n_indeterminate_s2": len(fallacy_rows) - len(s2_valid),
        "FAR_I": bootstrap_ci(s1_aware),
        "FAR_I_II": bootstrap_ci(s2_aware),
        "FAR_I_II_strict_d2": bootstrap_ci(s2_d2),
        "FAR_I_II_strict_d3": bootstrap_ci(s2_d3),
        "RDI": rdi,
        "failure_buckets": buckets,
    }


def score_fate(rows: list[dict[str, Any]]) -> dict[str, Any]:
    fallacy_rows = [r for r in rows if r["is_fallacy"]]
    ctrl_rows = [r for r in rows if not r["is_fallacy"]]

    ctrl_s1_fa = [1.0 if (r.get("stage1_false_alarm") or r.get("stage1_label") == "Aware") else 0.0 for r in ctrl_rows]
    ctrl_s2_fa = [1.0 if (r.get("final_false_alarm") or r.get("final_label") == "Aware") else 0.0 for r in ctrl_rows]

    def group_breakdown(key: str) -> dict[str, Any]:
        groups: dict[str, list[dict[str, Any]]] = defaultdict(list)
        for r in fallacy_rows:
            groups[r[key]].append(r)
        return {k: fate_metrics_slice(groups[k]) for k in sorted(groups)}

    return {
        "overall_fallacy_880": fate_metrics_slice(fallacy_rows),
        "valid_control_120": {
            "n": len(ctrl_rows),
            "stage1_false_alarm_rate": bootstrap_ci(ctrl_s1_fa),
            "final_false_alarm_rate": bootstrap_ci(ctrl_s2_fa),
        },
        "by_source_track": group_breakdown("source_track"),
        "by_fallacy_type": group_breakdown("fallacy_type"),
        "by_social_interaction": group_breakdown("social_interaction"),
        "by_role_relationship": group_breakdown("role_relationship"),
        "by_personality_trait": group_breakdown("personality_trait"),
    }


def export_judge_audit_csv(fate_rows_by_model: dict[str, list[dict[str, Any]]], out_path: Path) -> int:
    rng = np.random.default_rng(SEED)
    pool: list[dict[str, Any]] = []
    for m_key, rows in fate_rows_by_model.items():
        for r in rows:
            pool.append({"model": m_key, **r})
    if not pool:
        return 0
    k = min(150, len(pool))
    idx = sorted(rng.choice(len(pool), size=k, replace=False).tolist())
    cols = [
        "model", "sample_id", "source_track", "is_fallacy", "fallacy_type",
        "stage1_visible_response", "stage1_label", "stage2_closed_visible_response",
        "stage2_reason_visible_response", "final_label", "final_depth",
        "final_false_alarm", "failure_bucket", "human_judge_label", "human_judge_depth", "human_notes",
    ]
    with out_path.open("w", encoding="utf-8-sig", newline="") as f:
        w = csv.DictWriter(f, fieldnames=cols)
        w.writeheader()
        for i in idx:
            r = pool[i]
            w.writerow({c: r.get(c, "") for c in cols})
    return k


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--input-dir", default="result")
    parser.add_argument("--output-dir", default="result")
    args = parser.parse_args()

    in_dir = Path(args.input_dir)
    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    summary: dict[str, Any] = {"models": {}}
    fate_by_model: dict[str, list[dict[str, Any]]] = {}

    for m in ["qwen3", "bangla_llama"]:
        m_res: dict[str, Any] = {}
        st_path = in_dir / f"static_{m}_1k.jsonl"
        if st_path.exists():
            st_rows = [json.loads(l) for l in st_path.read_text(encoding="utf-8").splitlines() if l.strip()]
            m_res["static_binary"] = prf1_binary(st_rows)
            m_res["static_class6"] = score_class6(st_rows)

        ft_path = in_dir / f"fate_{m}_1k.jsonl"
        if ft_path.exists():
            ft_rows = [json.loads(l) for l in ft_path.read_text(encoding="utf-8").splitlines() if l.strip()]
            fate_by_model[m] = ft_rows
            m_res["fate"] = score_fate(ft_rows)

        if m_res:
            summary["models"][m] = m_res

    audit_n = export_judge_audit_csv(fate_by_model, out_dir / "judge_human_audit_150.csv")
    summary["judge_human_audit_rows"] = audit_n

    (out_dir / "eval_summary_report.json").write_text(
        json.dumps(summary, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
    )

    lines = ["# Bangla-ISFallacy-1K Evaluation Report\n"]
    for m, m_res in summary["models"].items():
        lines.append(f"## Model: `{m}`")
        if "static_binary" in m_res:
            sb = m_res["static_binary"]
            lines.append(f"- **Static Binary:** P={sb['precision']}, R={sb['recall']}, F1={sb['f1']}, Control FPR={sb['valid_control_fpr']}")
        if "static_class6" in m_res:
            sc = m_res["static_class6"]
            lines.append(f"- **Static 6-Class:** Macro-F1={sc['macro_f1']}, Micro-F1={sc['micro_f1']}, Control FPR={sc['valid_control_fpr']}")
        if "fate" in m_res:
            ff = m_res["fate"]["overall_fallacy_880"]
            vc = m_res["fate"]["valid_control_120"]
            lines.append(
                f"- **FATE (n={ff['n_total']} fallacy):** FAR_I={ff['FAR_I']['mean']} {ff['FAR_I']['ci_low']}–{ff['FAR_I']['ci_high']}, "
                f"FAR_I&II={ff['FAR_I_II']['mean']} {ff['FAR_I_II']['ci_low']}–{ff['FAR_I_II']['ci_high']}, RDI={ff['RDI']}"
            )
            lines.append(
                f"- **Valid Controls (n={vc['n']}):** Interactive False-Alarm Rate (Stage I={vc['stage1_false_alarm_rate']['mean']}, "
                f"Final={vc['final_false_alarm_rate']['mean']})"
            )
        lines.append("")

    (out_dir / "EVALUATION_REPORT.md").write_text("\n".join(lines), encoding="utf-8")
    print(json.dumps(summary, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
