"""下载 HotpotQA 验证集到 data/.hotpotqa_dev.json。

用法:
    python scripts/download_hotpotqa.py
"""

from __future__ import annotations

import json
import time
import urllib.error
import urllib.request
from pathlib import Path

DOWNLOAD_URLS = [
    "http://curtis.ml.cmu.edu/datasets/hotpot/hotpot_dev_distractor_v1.json",
    (
        "https://web.archive.org/web/20250512032701id_/"
        "http://curtis.ml.cmu.edu/datasets/hotpot/hotpot_dev_distractor_v1.json"
    ),
]

CHUNK_SIZE = 1 << 20  # 1 MiB
MAX_RETRIES = 3


def _fetch_bytes(url: str) -> bytes:
    last_err: Exception | None = None
    for attempt in range(1, MAX_RETRIES + 1):
        buf = bytearray()
        try:
            req = urllib.request.Request(
                url, headers={"User-Agent": "cot-reasoning/0.1"},
            )
            with urllib.request.urlopen(req, timeout=300) as resp:
                while True:
                    chunk = resp.read(CHUNK_SIZE)
                    if not chunk:
                        break
                    buf.extend(chunk)
            return bytes(buf)
        except Exception as e:
            last_err = e
            if attempt < MAX_RETRIES:
                wait = 5 * attempt
                print(f"  第 {attempt} 次失败: {e}，{wait}s 后重试...", flush=True)
                time.sleep(wait)
    raise RuntimeError(f"下载失败，最后错误: {last_err}")


def main() -> None:
    root = Path(__file__).resolve().parent.parent
    out = root / "data" / ".hotpotqa_dev.json"
    out.parent.mkdir(parents=True, exist_ok=True)

    raw: list[dict] | None = None
    for url in DOWNLOAD_URLS:
        print("正在下载 HotpotQA dev (distractor)...", flush=True)
        print(f"  来源: {url}", flush=True)
        try:
            data = _fetch_bytes(url)
            raw = json.loads(data.decode("utf-8"))
            break
        except Exception as e:
            print(f"  失败: {e}", flush=True)

    if raw is None:
        raise SystemExit(
            "下载失败。请检查网络后重试，或手动将 hotpot_dev_distractor_v1.json "
            f"放到 {out}"
        )

    records = [
        {
            "question": item["question"],
            "answer": item["answer"],
            "context": item["context"],
        }
        for item in raw
    ]

    with open(out, "w", encoding="utf-8") as f:
        json.dump(records, f, ensure_ascii=False)

    print(f"已保存 {len(records)} 条到 {out}", flush=True)


if __name__ == "__main__":
    main()
