"""HotpotQA IRCoT 策略 — python src/hotpotqa/ircot.py -n 100"""
from __future__ import annotations
import argparse, sys
from pathlib import Path

ROOT = Path(__file__).parent.parent.parent
sys.path.insert(0, str(ROOT / "src"))
from dotenv import load_dotenv; load_dotenv(ROOT / ".env")

from cot_reasoning.config import AppConfig
from cot_reasoning.llm.client import LLMClient
from cot_reasoning.output_paths import result_path
from cot_reasoning.hotpotqa_strategies import (
    load_hotpotqa, reason_ircot, run_strategy, token_f1, exact_match,
)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("-n", "--max-samples", type=int, default=100)
    parser.add_argument("--steps", type=int, default=3, help="IRCoT 检索步数（默认3）")
    args = parser.parse_args()

    config = AppConfig.from_yaml(str(ROOT / "configs" / "default.yaml"))
    config.resolve_api_key()
    client = LLMClient(
        api_key=config.llm.api_key, api_base=config.llm.api_base,
        model=config.llm.model, max_tokens=config.llm.max_tokens,
        temperature=0.0, top_p=config.llm.top_p, timeout=config.llm.timeout,
    )

    print(f"加载 HotpotQA（最多 {args.max_samples} 题）...", flush=True)
    samples = load_hotpotqa(ROOT / "data" / ".hotpotqa_dev.json", args.max_samples)
    print(f"共加载 {len(samples)} 题\n", flush=True)

    preds, avg_f1, avg_em, api_failed = run_strategy(
        lambda s: reason_ircot(s, client, num_steps=args.steps),
        samples, config.max_workers)
    n_valid = len(samples) - api_failed
    print(f"  IRCoT ({args.steps}步)  EM: {avg_em:.2%}  F1: {avg_f1:.2%}  "
          f"(API失败 {api_failed}/{len(samples)}; 参与统计 {n_valid}题)", flush=True)

    out = result_path(ROOT, config.output_dir, config.llm.model,
                      "results_ircot_hotpotqa.txt")
    with open(out, "w", encoding="utf-8") as f:
        f.write(f"IRCoT ({args.steps}步)\nEM: {avg_em:.2%}\nF1: {avg_f1:.2%}\n"
                f"API失败: {api_failed}/{len(samples)}, 参与统计: {n_valid}题\n\n")
        for s, p in zip(samples, preds):
            em = "1" if p is not None and exact_match(p, s.gold_answer) else "0"
            f1 = f"{token_f1(p, s.gold_answer):.2f}" if p is not None else "N/A"
            f.write(f"Q: {s.question}\nPred: {p}\nGold: {s.gold_answer}\nEM={em} F1={f1}\n\n")
    print(f"明细: {out}", flush=True)


if __name__ == "__main__":
    main()
