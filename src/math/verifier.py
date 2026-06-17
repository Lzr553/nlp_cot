"""Step-Aware Verifier — python math/verifier.py -n 50 [--paths 5 --workers 3]"""
from _common import ROOT, base_parser, setup, print_result
from cot_reasoning.math_strategies import reason_verifier, run_strategy, save_detail
from pathlib import Path

def main():
    p = base_parser()
    p.add_argument("--paths", type=int, default=5, help="采样路径数（默认5）")
    p.add_argument("--workers", type=int, default=3,
                   help="并发数（Verifier 调用量大，建议 3）")
    args = p.parse_args()
    config, client_det, client_sample, samples = setup(args)
    config.max_workers = args.workers

    preds, acc, api_failed, fmt_failed = run_strategy(
        lambda s: reason_verifier(s, client_sample, client_det, num_paths=args.paths),
        samples, config.max_workers)
    print_result(f"Step-Aware Verifier ({args.paths}路)",
                 acc, api_failed, fmt_failed, len(samples))

    out = ROOT / "output" / "math_detail_verifier.txt"
    save_detail(out, config.llm.model, "Step-Aware Verifier", samples, preds)
    print(f"明细: {out}", flush=True)

if __name__ == "__main__":
    main()
