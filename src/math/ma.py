"""Multi-Agent Debate — python math/ma.py -n 50 [--agents 3 --rounds 2]"""
from _common import ROOT, base_parser, setup, print_result
from cot_reasoning.math_strategies import reason_multi_agent, run_strategy, save_detail
from pathlib import Path

def main():
    p = base_parser()
    p.add_argument("--agents", type=int, default=3, help="Agent 数量（默认3）")
    p.add_argument("--rounds", type=int, default=2, help="辩论轮数（默认2）")
    args = p.parse_args()
    config, _, client_sample, samples = setup(args)

    preds, acc, api_failed, fmt_failed = run_strategy(
        lambda s: reason_multi_agent(s, client_sample,
                                     num_agents=args.agents, debate_rounds=args.rounds),
        samples, config.max_workers)
    print_result(f"Multi-Agent ({args.agents}agent {args.rounds}轮)",
                 acc, api_failed, fmt_failed, len(samples))

    out = ROOT / "output" / "math_detail_ma.txt"
    save_detail(out, config.llm.model, "Multi-Agent Debate", samples, preds)
    print(f"明细: {out}", flush=True)

if __name__ == "__main__":
    main()
