"""Self-Consistency — python math/sc.py -n 50 [--paths 5]"""
import argparse
from _common import ROOT, base_parser, setup, print_result
from cot_reasoning.math_strategies import reason_sc, run_strategy, save_detail
from pathlib import Path

def main():
    p = base_parser()
    p.add_argument("--paths", type=int, default=5, help="采样路径数（默认5）")
    args = p.parse_args()
    config, _, client_sample, samples = setup(args)

    preds, acc, api_failed, fmt_failed = run_strategy(
        lambda s: reason_sc(s, client_sample, num_paths=args.paths),
        samples, config.max_workers)
    print_result(f"Self-Consistency ({args.paths}路)", acc, api_failed, fmt_failed, len(samples))

    out = ROOT / "output" / "math_detail_sc.txt"
    save_detail(out, config.llm.model, f"SC({args.paths}路)", samples, preds)
    print(f"明细: {out}", flush=True)

if __name__ == "__main__":
    main()
