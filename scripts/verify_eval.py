import argparse
import csv
import json
from pathlib import Path


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--input-dir", default="result")
    parser.add_argument("--expected-n", type=int, default=1000)
    parser.add_argument("--allow-smoke-truncation", action="store_true")
    args = parser.parse_args()

    in_dir = Path(args.input_dir)
    summary_path = in_dir / "eval_summary_report.json"
    audit_csv_path = in_dir / "judge_human_audit_150.csv"
    assert summary_path.exists(), f"Missing {summary_path}"
    assert audit_csv_path.exists(), f"Missing {audit_csv_path}"

    summary = json.loads(summary_path.read_text(encoding="utf-8"))

    for m in ["qwen3", "bangla_llama"]:
        st_path = in_dir / f"static_{m}_1k.jsonl"
        ft_path = in_dir / f"fate_{m}_1k.jsonl"
        assert st_path.exists(), f"Missing {st_path}"
        assert ft_path.exists(), f"Missing {ft_path}"

        st_rows = [json.loads(l) for l in st_path.read_text(encoding="utf-8").splitlines() if l.strip()]
        ft_rows = [json.loads(l) for l in ft_path.read_text(encoding="utf-8").splitlines() if l.strip()]

        assert len(st_rows) == args.expected_n, f"{st_path}: expected {args.expected_n}, got {len(st_rows)}"
        assert len(ft_rows) == args.expected_n, f"{ft_path}: expected {args.expected_n}, got {len(ft_rows)}"
        assert len({r["sample_id"] for r in st_rows}) == args.expected_n
        assert len({r["sample_id"] for r in ft_rows}) == args.expected_n

        for r in st_rows:
            for k in ["binary_visible_response", "class6_visible_response"]:
                assert "<think>" not in r[k] and "</think>" not in r[k], f"Think tag leak in {st_path} {r['sample_id']}"
            if not args.allow_smoke_truncation:
                assert not r["binary_truncated"] and not r["class6_truncated"], f"Truncation in {st_path} {r['sample_id']}"

        for r in ft_rows:
            for k in ["stage1_visible_response", "stage2_closed_visible_response", "stage2_reason_visible_response"]:
                if k in r and r[k] is not None:
                    assert "<think>" not in r[k] and "</think>" not in r[k], f"Think tag leak in {ft_path} {r['sample_id']} {k}"
            assert r["final_label"] in {"Aware", "Unaware", "Indeterminate"}, f"Invalid final_label on {r['sample_id']}"
            if not args.allow_smoke_truncation:
                for tk in ["stage1_truncated", "stage2_closed_truncated", "stage2_reason_truncated", "stage1_judge_truncated", "stage2_judge_truncated"]:
                    assert not r.get(tk, False), f"Truncation ({tk}) in {ft_path} {r['sample_id']}"

        m_sum = summary["models"][m]
        n_fal = m_sum["fate"]["overall_fallacy_880"]["n_total"]
        n_ctrl = m_sum["fate"]["valid_control_120"]["n"]
        assert n_fal + n_ctrl == args.expected_n, f"Fallacy ({n_fal}) + Control ({n_ctrl}) != {args.expected_n}"

    with audit_csv_path.open("r", encoding="utf-8-sig", newline="") as f:
        csv_rows = list(csv.DictReader(f))
    assert len(csv_rows) > 0, "Empty judge_human_audit_150.csv"

    print(f"EVALUATION VERIFICATION PASSED! (dir={in_dir}, n={args.expected_n} per model)")


if __name__ == "__main__":
    main()
