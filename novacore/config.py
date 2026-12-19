"""NovaCore configuration: dataclasses + YAML load/save."""
from __future__ import annotations

from dataclasses import asdict, dataclass, field, fields
from pathlib import Path

import yaml


@dataclass
class ModelConfig:
    vocab_size: int = 8192
    d_model: int = 256
    n_layers: int = 4
    n_heads: int = 4
    n_kv_heads: int = 2
    max_seq_len: int = 256
    ffn_hidden: int = 768
    dropout: float = 0.0
    rope_theta: float = 10000.0
    norm_eps: float = 0.00001
    tie_embeddings: bool = True

    def __post_init__(self) -> None:
        # Type coercion
        self.vocab_size = int(self.vocab_size)
        self.d_model = int(self.d_model)
        self.n_layers = int(self.n_layers)
        self.n_heads = int(self.n_heads)
        self.n_kv_heads = int(self.n_kv_heads)
        self.max_seq_len = int(self.max_seq_len)
        self.ffn_hidden = int(self.ffn_hidden)
        self.dropout = float(self.dropout)
        self.rope_theta = float(self.rope_theta)
        self.norm_eps = float(self.norm_eps)
        
        if self.d_model % self.n_heads != 0:
            raise ValueError("d_model must be divisible by n_heads")
        if self.n_heads % self.n_kv_heads != 0:
            raise ValueError("n_heads must be divisible by n_kv_heads (GQA)")

    @property
    def head_dim(self) -> int:
        return self.d_model // self.n_heads

    def n_params(self) -> int:
        d, V = self.d_model, self.vocab_size
        kv_dim = self.n_kv_heads * self.head_dim
        attn = d * d + 2 * d * kv_dim + d * d
        mlp = 3 * d * self.ffn_hidden
        per_layer = attn + mlp + 2 * d
        emb = V * d
        head = 0 if self.tie_embeddings else V * d
        return emb + self.n_layers * per_layer + d + head


@dataclass
class DataConfig:
    tokenizer_path: str = "data/tokenizers/bpe8k.json"
    train_bin: str = "data/tokenized/train.bin"
    val_bin: str = "data/tokenized/val.bin"


@dataclass
class TrainConfig:
    batch_size: int = 8
    grad_accum: int = 4
    max_steps: int = 1000
    lr: float = 0.0003
    min_lr: float = 0.00003
    warmup_steps: int = 100
    weight_decay: float = 0.1
    beta1: float = 0.9
    beta2: float = 0.95
    grad_clip: float = 1.0
    log_every: int = 10
    eval_every: int = 100
    ckpt_every: int = 250
    device: str = "auto"
    dtype: str = "auto"
    threads: int = 0
    compile: bool = False
    seed: int = 1337
    out_dir: str = "checkpoints/nano"


@dataclass
class NovaConfig:
    name: str = "nano"
    model: ModelConfig = field(default_factory=ModelConfig)
    data: DataConfig = field(default_factory=DataConfig)
    train: TrainConfig = field(default_factory=TrainConfig)

    @property
    def tokens_per_step(self) -> int:
        return self.train.batch_size * self.train.grad_accum * self.model.max_seq_len

    @classmethod
    def load(cls, path):
        raw = yaml.safe_load(Path(path).read_text(encoding="utf-8")) or {}
        return cls(
            name=raw.get("name", "nano"),
            model=_build(ModelConfig, raw.get("model")),
            data=_build(DataConfig, raw.get("data")),
            train=_build(TrainConfig, raw.get("train")),
        )

    def save(self, path) -> None:
        p = Path(path)
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(
            yaml.safe_dump(asdict(self), sort_keys=False, allow_unicode=True),
            encoding="utf-8",
        )


def _build(dc, payload):
    names = {f.name for f in fields(dc)}
    return dc(**{k: v for k, v in (payload or {}).items() if k in names})
