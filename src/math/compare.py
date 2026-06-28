"""全策略对比 — python src/math/compare.py -n 50

依次运行所有策略并输出对比表。适合需要一次性跑完所有策略时使用。
"""
from _common import ROOT, base_parser, setup, print_result, result_path
from cot_reasoning.math_strategies import (
    reason_direct, reason_cot, reason_sc, reason_multi_agent, reason_verifier,
    run_strategy, save_results,
)

def main():
    p = base_parser()
    p.add_argument("--workers-verifier", type=int, default=3,
                   help="Verifier 并发数（调用量大，建议 3）")
    args = p.parse_args()
    config, client_det, client_sample, samples = setup(args)

    strategies = [
        ("Direct (无CoT)",        "direct",   lambda s: reason_direct(s, client_det)),
        ("Few-shot CoT",          "cot",      lambda s: reason_cot(s, client_det)),
        ("Self-Consistency (SC)", "sc",       lambda s: reason_sc(s, client_sample, num_paths=5)),
        ("Multi-Agent Debate",    "ma",       lambda s: reason_multi_agent(s, client_sample)),
        ("Step-Aware Verifier",   "verifier", lambda s: reason_verifier(s, client_sample, client_det)),
    ]

    results: dict[str, float] = {}
    stats: dict[str, tuple[int, int]] = {}
    for label, slug, fn in strategies:
        workers = args.workers_verifier if slug == "verifier" else config.max_workers
        print(f">>> [{label}] ...", flush=True)
        preds, acc, api_failed, fmt_failed = run_strategy(fn, samples, workers)
        results[label] = acc
        stats[label] = (api_failed, fmt_failed)
        print_result(label, acc, api_failed, fmt_failed, len(samples))

        out = result_path(config, f"results_{slug}_math.txt")
        save_results(out, label, config.llm.model, samples, preds,
                     acc, api_failed, fmt_failed)
        print(f"  已保存: {out}", flush=True)

    print("\n" + "=" * 55, flush=True)
    print(f"  MATH 对比  [{config.llm.model}]  Level {args.min_level}-{args.max_level}", flush=True)
    print("=" * 55, flush=True)
    prev = None
    for label, acc in results.items():
        delta = f"  Δ{acc - prev:+.1%}" if prev is not None else ""
        print(f"  {label:<25} {acc:.2%}{delta}", flush=True)
        prev = acc
    print("=" * 55, flush=True)

    compare_out = result_path(config, "results_math_compare.txt")
    with open(compare_out, "w", encoding="utf-8") as f:
        f.write(f"MATH 五策略对比\n")
        f.write(f"模型: {config.llm.model}\n")
        f.write(f"Level: {args.min_level}-{args.max_level}  题量: {len(samples)}\n\n")
        prev = None
        for label, acc in results.items():
            api_failed, fmt_failed = stats[label]
            n_valid = len(samples) - api_failed
            delta = f"  Δ{acc - prev:+.2%}" if prev is not None else ""
            f.write(
                f"{label}: {acc:.2%}{delta}  "
                f"(API失败 {api_failed}/{len(samples)}, "
                f"无答案 {fmt_failed}, 参与统计 {n_valid}题)\n"
            )
            prev = acc
    print(f"\n对比汇总: {compare_out}", flush=True)

if __name__ == "__main__":
    main()
