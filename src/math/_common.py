"""公共初始化：加载配置、构建 LLM 客户端、加载样本。"""
from __future__ import annotations
import argparse, sys
from pathlib import Path

ROOT = Path(__file__).parent.parent.parent
sys.path.insert(0, str(ROOT / "src"))

from dotenv import load_dotenv
load_dotenv(ROOT / ".env")

from cot_reasoning.config import AppConfig
from cot_reasoning.data.math_dataset import load_math
from cot_reasoning.llm.client import LLMClient


def base_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser()
    p.add_argument("-n", "--max-samples", type=int, default=50)
    p.add_argument("--min-level", type=int, default=5)
    p.add_argument("--max-level", type=int, default=5)
    return p


def setup(args):
    config = AppConfig.from_yaml(str(ROOT / "configs" / "default.yaml"))
    config.resolve_api_key()

    client_det = LLMClient(
        api_key=config.llm.api_key, api_base=config.llm.api_base,
        model=config.llm.model, max_tokens=config.llm.max_tokens,
        temperature=0.0, top_p=config.llm.top_p, timeout=config.llm.timeout,
    )
    client_sample = LLMClient(
        api_key=config.llm.api_key, api_base=config.llm.api_base,
        model=config.llm.model, max_tokens=config.llm.max_tokens,
        temperature=0.7, top_p=config.llm.top_p, timeout=config.llm.timeout,
    )

    print(f"模型: {config.llm.model}", flush=True)
    print(f"加载 MATH Level {args.min_level}-{args.max_level}（最多 {args.max_samples} 题）...", flush=True)
    samples = load_math(max_samples=args.max_samples,
                        min_level=args.min_level, max_level=args.max_level)
    print(f"共加载 {len(samples)} 题\n", flush=True)

    return config, client_det, client_sample, samples


def print_result(label: str, acc: float, api_failed: int,
                 fmt_failed: int, total: int) -> None:
    n_valid = total - api_failed
    print(f"  {label:<25} {acc:.2%}  "
          f"(API失败 {api_failed}/{total} 剔除; 无答案 {fmt_failed} 计错; 参与统计 {n_valid}题)",
          flush=True)


def result_path(config, filename: str) -> Path:
    """output/{model_name}/{filename}"""
    from cot_reasoning.output_paths import result_path as _rp
    return _rp(ROOT, config.output_dir, config.llm.model, filename)
