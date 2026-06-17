"""Direct（无 CoT 基线）— python math/direct.py -n 50"""
from _common import ROOT, base_parser, setup, print_result
from cot_reasoning.math_strategies import reason_direct, run_strategy, save_detail
from pathlib import Path

def main():
    args = base_parser().parse_args()
    config, client_det, _, samples = setup(args)

    preds, acc, api_failed, fmt_failed = run_strategy(
        lambda s: reason_direct(s, client_det), samples, config.max_workers)
    print_result("Direct (无CoT)", acc, api_failed, fmt_failed, len(samples))

    out = ROOT / "output" / "math_detail_direct.txt"
    save_detail(out, config.llm.model, "Direct", samples, preds)
    print(f"明细: {out}", flush=True)

if __name__ == "__main__":
    main()
