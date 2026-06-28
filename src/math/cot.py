"""Few-shot CoT — python src/math/cot.py -n 50"""
from _common import ROOT, base_parser, setup, print_result, result_path
from cot_reasoning.math_strategies import reason_cot, run_strategy, save_results

def main():
    args = base_parser().parse_args()
    config, client_det, _, samples = setup(args)

    preds, acc, api_failed, fmt_failed = run_strategy(
        lambda s: reason_cot(s, client_det), samples, config.max_workers)
    print_result("Few-shot CoT", acc, api_failed, fmt_failed, len(samples))

    out = result_path(config, "results_cot_math.txt")
    save_results(out, "Few-shot CoT", config.llm.model, samples, preds,
                 acc, api_failed, fmt_failed)
    print(f"结果: {out}", flush=True)

if __name__ == "__main__":
    main()
