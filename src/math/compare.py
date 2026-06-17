"""全策略对比 — python math/compare.py -n 50

依次运行所有策略并输出对比表。适合需要一次性跑完所有策略时使用。
"""
from _common import base_parser, setup, print_result
from cot_reasoning.math_strategies import (
    reason_direct, reason_cot, reason_sc, reason_multi_agent, reason_verifier,
    run_strategy,
)

def main():
    p = base_parser()
    p.add_argument("--workers-verifier", type=int, default=3,
                   help="Verifier 并发数（调用量大，建议 3）")
    args = p.parse_args()
    config, client_det, client_sample, samples = setup(args)

    strategies = [
        ("Direct (无CoT)",        lambda s: reason_direct(s, client_det)),
        ("Few-shot CoT",          lambda s: reason_cot(s, client_det)),
        ("Self-Consistency (SC)", lambda s: reason_sc(s, client_sample, num_paths=5)),
        ("Multi-Agent Debate",    lambda s: reason_multi_agent(s, client_sample)),
        ("Step-Aware Verifier",   lambda s: reason_verifier(s, client_sample, client_det)),
    ]

    results: dict[str, float] = {}
    for label, fn in strategies:
        workers = args.workers_verifier if "Verifier" in label else config.max_workers
        print(f">>> [{label}] ...", flush=True)
        _, acc, api_failed, fmt_failed = run_strategy(fn, samples, workers)
        results[label] = acc
        print_result(label, acc, api_failed, fmt_failed, len(samples))

    print("\n" + "=" * 55, flush=True)
    print(f"  MATH 对比  [{config.llm.model}]  Level {args.min_level}-{args.max_level}", flush=True)
    print("=" * 55, flush=True)
    prev = None
    for label, acc in results.items():
        delta = f"  Δ{acc - prev:+.1%}" if prev is not None else ""
        print(f"  {label:<25} {acc:.2%}{delta}", flush=True)
        prev = acc
    print("=" * 55, flush=True)

if __name__ == "__main__":
    main()
