"""Few-shot CoT — python math/cot.py -n 50"""
from _common import ROOT, base_parser, setup, print_result
from cot_reasoning.math_strategies import reason_cot, run_strategy, save_detail
from pathlib import Path

def main():
    args = base_parser().parse_args()
    config, client_det, _, samples = setup(args)

    preds, acc, api_failed, fmt_failed = run_strategy(
        lambda s: reason_cot(s, client_det), samples, config.max_workers)
    print_result("Few-shot CoT", acc, api_failed, fmt_failed, len(samples))

    out = ROOT / "output" / "math_detail_cot.txt"
    save_detail(out, config.llm.model, "Few-shot CoT", samples, preds)
    print(f"明细: {out}", flush=True)

if __name__ == "__main__":
    main()
