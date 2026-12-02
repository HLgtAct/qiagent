"""Manifest 的规范化与摘要计算。

Manifest 是一份声明清单（这里是 JSON）。为了让“同样的内容永远得到同样的
摘要”，序列化必须确定：键排序、无多余空白、UTF-8 编码。摘要只覆盖 `hash`
之外的字段，否则会出现“算完再写回、写回又改变摘要”的循环。
"""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Any

from pydantic import BaseModel


def canonical_json(data: dict[str, Any]) -> str:
    return json.dumps(
        data,
        sort_keys=True,
        ensure_ascii=False,
        separators=(",", ":"),
    )


def sha256_hex(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def file_sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def manifest_hash(manifest: dict[str, Any]) -> str:
    body = {key: value for key, value in manifest.items() if key != "hash"}
    return sha256_hex(canonical_json(body))


def seal(manifest: dict[str, Any]) -> dict[str, Any]:
    sealed = dict(manifest)
    sealed["hash"] = manifest_hash(sealed)
    return sealed


def verify(manifest: dict[str, Any]) -> bool:
    expected = manifest.get("hash")
    return expected == manifest_hash(manifest)


class SubjectManifest(BaseModel):
    """被测对象快照：锁定待测 Agent 系统的全部变量。"""

    model_name: str
    temperature: float
    system_prompt_hash: str
    tools_schema_hash: str
    rag_config: dict[str, Any]
    enable_best_of_n: bool
    git_commit: str

    def fingerprint(self) -> str:
        return sha256_hex(canonical_json(self.model_dump()))[:16]


class BenchmarkManifest(BaseModel):
    """评测标尺快照：锁定考题与裁判标准。"""

    dataset_name: str
    dataset_sha256: str
    judge_model: str
    rubric_prompt_hash: str
    metric_script_version: str

    def fingerprint(self) -> str:
        return sha256_hex(canonical_json(self.model_dump()))[:16]


def assert_comparable(baseline: BenchmarkManifest, candidate: BenchmarkManifest) -> None:
    """回归对比门禁：标尺指纹不一致时禁止对比，杜绝"换了尺子量身高"。"""
    if baseline.fingerprint() != candidate.fingerprint():
        raise ValueError(
            "BenchmarkManifest 指纹不一致，禁止对比: "
            f"{baseline.fingerprint()} != {candidate.fingerprint()}"
        )


def _demo() -> None:
    prompts = Path(__file__).parent.parent.parent / "old" / "prompts.py"

    manifest = {
        "kind": "sut",
        "name": "muti-agent-demo",
        "model": "scripted-demo",
        "temperature": 0.0,
        "prompt_file": "old/prompts.py",
        "prompt_sha256": file_sha256(prompts),
    }

    print("canonical json:")
    print(canonical_json(manifest))
    print()

    sealed = seal(manifest)
    print("hash:", sealed["hash"])
    print("verify(sealed):", verify(sealed))
    print()

    tampered = dict(sealed)
    tampered["temperature"] = 0.7
    print("tamper temperature -> 0.7")
    print("verify(tampered):", verify(tampered))
    print("old hash:", sealed["hash"])
    print("new hash:", manifest_hash(tampered))


if __name__ == "__main__":
    _demo()
