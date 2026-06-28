"""实验结果输出路径 — 按模型名分子目录。"""

from __future__ import annotations

import re
from pathlib import Path


def sanitize_model_name(model: str) -> str:
    """将模型名转为安全的目录名。"""
    name = re.sub(r"[^\w\-.]", "_", model.strip())
    return name or "unknown"


def model_output_dir(project_root: Path, output_dir: str, model: str) -> Path:
    """返回 output/{model_name}/ 目录并确保存在。"""
    base = project_root / Path(output_dir.lstrip("./\\"))
    out = base / sanitize_model_name(model)
    out.mkdir(parents=True, exist_ok=True)
    return out


def result_path(project_root: Path, output_dir: str, model: str, filename: str) -> Path:
    """返回 output/{model_name}/{filename}。"""
    return model_output_dir(project_root, output_dir, model) / filename
