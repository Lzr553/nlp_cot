"""Direct（无 CoT 基线）— python src/math/direct.py -n 50"""
from _common import ROOT, base_parser, setup, print_result, result_path
from cot_reasoning.math_strategies import reason_direct, run_strategy, save_results

def main():
    args = base_parser().parse_args()
    config, client_det, _, samples = setup(args)

    preds, acc, api_failed, fmt_failed = run_strategy(
        lambda s: reason_direct(s, client_det), samples, config.max_workers)
    print_result("Direct (无CoT)", acc, api_failed, fmt_failed, len(samples))

    out = result_path(config, "results_direct_math.txt")
    save_results(out, "Direct (无CoT)", config.llm.model, samples, preds,
                 acc, api_failed, fmt_failed)
    print(f"结果: {out}", flush=True)

if __name__ == "__main__":
    main()
