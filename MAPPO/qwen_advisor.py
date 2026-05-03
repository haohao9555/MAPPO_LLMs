# qwen_advisor.py
from __future__ import annotations
import json
from dataclasses import dataclass
from typing import Any, Dict, Optional

try:
    from langchain_ollama import ChatOllama
except ImportError:
    ChatOllama = None


@dataclass
class AdvisorConfig:
    enabled: bool = False#是否启用建议功能
    model: str = "qwen2.5:3b"
    temperature: float = 0.2

    # 每隔多少个 episode 给一次建议
    every_n_episodes: int = 5

    # 是否自动应用建议
    auto_apply: bool = True

    # 安全范围（防止乱改）
    lr_min: float = 1e-6
    lr_max: float = 3e-4
    clip_min: float = 0.05
    clip_max: float = 0.30
    ent_min: float = 0.0
    ent_max: float = 0.1
    vf_min: float = 0.0
    vf_max: float = 1.0
    epochs_min: int = 1
    epochs_max: int = 20


class QwenAdvisor:
    def __init__(self, cfg: AdvisorConfig):
        self.cfg = cfg
        self.llm = None
        if cfg.enabled:
            if ChatOllama is None:
                raise ImportError("langchain_ollama is required when AdvisorConfig.enabled=True")
            self.llm = ChatOllama(model=cfg.model, temperature=cfg.temperature)

    def advise(self, episode: int, metrics: Dict[str, Any]) -> Optional[Dict[str, Any]]:
        if not self.cfg.enabled:
            return None
        if self.llm is None:
            return None
        if (episode + 1) % self.cfg.every_n_episodes != 0:#每隔n个episode建议一次
            return None

        system = (
            "You are an RL training advisor for PPO/MAPPO. "
            "Return ONLY valid JSON (no markdown, no explanation text)."
        )

        # 只允许输出这些字段，便于直接写回
        schema = {
            "lr": "float|null",
            "clip_coef": "float|null",
            "ent_coef": "float|null",
            "vf_coef": "float|null",
            "update_epochs": "int|null",#update_epochs表示每次同一批采样数据训练的轮数
            "notes": "string"
        }
#payload要发送出去的一包数据
        user_payload = {
            "task": "Suggest hyperparameter adjustments given the latest PPO/MAPPO metrics.",
            "allowed_fields": list(schema.keys()),
            "safety_ranges": {
                "lr": [self.cfg.lr_min, self.cfg.lr_max],
                "clip_coef": [self.cfg.clip_min, self.cfg.clip_max],
                "ent_coef": [self.cfg.ent_min, self.cfg.ent_max],
                "vf_coef": [self.cfg.vf_min, self.cfg.vf_max],
                "update_epochs": [self.cfg.epochs_min, self.cfg.epochs_max],
            },
            "metrics": metrics,
            "output_schema": schema
        }

        try:
            text = self.llm.invoke(
                [
                    ("system", system),
                    ("user", json.dumps(user_payload, ensure_ascii=False))
                ]
            ).content
            rec = json.loads(text)
            return self._clamp_and_filter(rec)
        except Exception:#如果异常就返回None，说明没有得到有效的建议
            return None

    def _clamp_and_filter(self, rec: Dict[str, Any]) -> Dict[str, Any]:
        allowed = {"lr", "clip_coef", "ent_coef", "vf_coef", "update_epochs", "notes"}
        out = {k: rec.get(k) for k in allowed if k in rec}#从rec中提取allowed字段，如果字段存在就保留，否则丢弃

        def clamp_float(key: str, lo: float, hi: float):
            if key in out and out[key] is not None:
                out[key] = float(out[key])
                out[key] = max(lo, min(hi, out[key]))

        def clamp_int(key: str, lo: int, hi: int):#给epochs用
            if key in out and out[key] is not None:
                out[key] = int(out[key])
                out[key] = max(lo, min(hi, out[key]))

        clamp_float("lr", self.cfg.lr_min, self.cfg.lr_max)
        clamp_float("clip_coef", self.cfg.clip_min, self.cfg.clip_max)
        clamp_float("ent_coef", self.cfg.ent_min, self.cfg.ent_max)
        clamp_float("vf_coef", self.cfg.vf_min, self.cfg.vf_max)
        clamp_int("update_epochs", self.cfg.epochs_min, self.cfg.epochs_max)

        if "notes" not in out:
            out["notes"] = ""
        return out
