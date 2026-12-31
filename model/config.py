from __future__ import annotations

from dataclasses import asdict, dataclass, field
import hashlib
import json
from typing import Any, Dict, Iterable, Sequence, Tuple

GRID_3X3_ID = 0
GRID_4X4_ID = 1
GRID_5X5_ID = 2
NUM_GRIDS = 3
ALL_GRIDS_MASK = 0x7

GRID_NAME_TO_ID: Dict[str, int] = {"3x3": 0, "4x4": 1, "5x5": 2, "3": 0, "4": 1, "5": 2}
GRID_ID_TO_NAME: Dict[int, str] = {0: "3x3", 1: "4x4", 2: "5x5"}


@dataclass(frozen=True)
class GridSpec:
    grid_id: int
    name: str
    n: int
    k_scale: float
    cell_offset: int
    miniboard_offset: int
    head_idx: int = 0

    @property
    def num_miniboards(self) -> int:
        return self.n * self.n

    @property
    def num_cells(self) -> int:
        return self.n * self.n * self.n * self.n

    @property
    def num_lines(self) -> int:
        return 2 * self.n + 2


DEFAULT_GRID_SPECS: Tuple[GridSpec, ...] = (
    GridSpec(grid_id=0, name="3x3", n=3, k_scale=588.45, cell_offset=0, miniboard_offset=0, head_idx=0),
    GridSpec(grid_id=1, name="4x4", n=4, k_scale=887.95, cell_offset=81, miniboard_offset=9, head_idx=1),
    GridSpec(grid_id=2, name="5x5", n=5, k_scale=1450.0, cell_offset=337, miniboard_offset=25, head_idx=2),
)

TOTAL_GRID_CELLS = 81 + 256 + 625
TOTAL_GRID_MINIBOARDS = 9 + 16 + 25


def grid_mask_from_specs(grids: Sequence[GridSpec]) -> int:
    mask = 0
    for g in grids:
        mask |= 1 << g.grid_id
    return mask


def parse_grid_mask(spec: str) -> int:
    s = spec.strip().lower()
    if not s or s == "all":
        return ALL_GRIDS_MASK
    mask = 0
    for tok in s.split(","):
        t = tok.strip()
        if not t:
            continue
        if t in GRID_NAME_TO_ID:
            gid = GRID_NAME_TO_ID[t]
        else:
            gid = int(t)
        if gid < 0 or gid >= NUM_GRIDS:
            raise ValueError(f"invalid grid id: {t}")
        mask |= 1 << gid
    if mask == 0:
        raise ValueError("grid mask cannot be empty")
    return mask


def build_grid_specs(
    grid_mask: int = ALL_GRIDS_MASK,
    k_scales: Sequence[float] = (588.45, 887.95, 1450.0),
) -> Tuple[GridSpec, ...]:
    if grid_mask <= 0 or (grid_mask & ~ALL_GRIDS_MASK) != 0:
        raise ValueError(f"invalid grid_mask: {grid_mask}")
    if len(k_scales) != NUM_GRIDS:
        raise ValueError("k_scales must have 3 entries (3x3, 4x4, 5x5)")
    out = []
    cell_off = 0
    mb_off = 0
    head_idx = 0
    for base in DEFAULT_GRID_SPECS:
        if (grid_mask >> base.grid_id) & 1:
            g = GridSpec(
                grid_id=base.grid_id,
                name=base.name,
                n=base.n,
                k_scale=float(k_scales[base.grid_id]),
                cell_offset=cell_off,
                miniboard_offset=mb_off,
                head_idx=head_idx,
            )
            out.append(g)
            cell_off += g.num_cells
            mb_off += g.num_miniboards
            head_idx += 1
    return tuple(out)


@dataclass(frozen=True)
class FeatureConfig:
    grid_mask: int = ALL_GRIDS_MASK
    total_cells: int = TOTAL_GRID_CELLS
    total_miniboards: int = TOTAL_GRID_MINIBOARDS
    num_grids: int = NUM_GRIDS
    use_tactical_context: bool = True
    virtual_factorizer_dim: int = 32
    use_factorizer: bool = True
    max_active_features: int = 768
    max_delta_features: int = 64

    @classmethod
    def for_grids(
        cls,
        grids: Sequence[GridSpec],
        use_factorizer: bool = True,
        use_tactical_context: bool = True,
    ) -> "FeatureConfig":
        mask = grid_mask_from_specs(grids)
        total_cells = sum(g.num_cells for g in grids)
        total_mbs = sum(g.num_miniboards for g in grids)
        return cls(
            grid_mask=mask,
            total_cells=total_cells,
            total_miniboards=total_mbs,
            num_grids=len(grids),
            use_tactical_context=use_tactical_context,
            use_factorizer=use_factorizer,
        )

    @property
    def cell_perspective_dim(self) -> int:
        return 2 * self.total_cells + 2 * self.total_miniboards

    @property
    def macro_board_dim(self) -> int:
        return 4 * self.total_miniboards + self.num_grids + self.num_grids + 2 * 9 * self.num_grids

    @property
    def line_threats_dim(self) -> int:
        return (
            4 * self.total_miniboards
            + 2 * self.total_miniboards
            + 4 * self.num_grids
            + 16 * self.num_grids
            + 2 * self.num_grids
            + 2 * self.num_grids
        )

    @property
    def tactical_context_dim(self) -> int:
        return (20 * self.num_grids) if self.use_tactical_context else 0

    @property
    def cell_offset(self) -> int:
        return 0

    @property
    def macro_offset(self) -> int:
        return self.cell_perspective_dim

    @property
    def threat_offset(self) -> int:
        return self.cell_perspective_dim + self.macro_board_dim

    @property
    def tactical_offset(self) -> int:
        return self.threat_offset + self.line_threats_dim

    @property
    def virtual_offset(self) -> int:
        return self.tactical_offset + self.tactical_context_dim

    @property
    def primary_dim(self) -> int:
        return self.virtual_offset

    @property
    def total_dim(self) -> int:
        return self.primary_dim + (self.virtual_factorizer_dim if self.use_factorizer else 0)

    def feature_hash(self) -> int:
        payload = (
            f"NN3U_FEAT_V2:m{self.grid_mask}:{self.cell_perspective_dim}:{self.macro_board_dim}:"
            f"{self.line_threats_dim}:{self.tactical_context_dim}:{self.virtual_factorizer_dim}:"
            f"{int(self.use_factorizer)}:{int(self.use_tactical_context)}"
        ).encode("ascii")
        return int.from_bytes(hashlib.sha256(payload).digest()[:4], "little")


@dataclass(frozen=True)
class ArchitectureConfig:
    ft_dim: int = 512
    num_heads: int = NUM_GRIDS
    l1_dim: int = 32
    l2_dim: int = 32
    l3_dim: int = 32
    out_dim: int = 1
    activation: str = "screlu"
    use_pairwise_ft: bool = False
    residual_l2_l3: bool = True

    @property
    def ft_concat_dim(self) -> int:
        return self.ft_dim if self.use_pairwise_ft else 2 * self.ft_dim

    def validate(self) -> None:
        if self.ft_dim <= 0 or (self.ft_dim % 32) != 0:
            raise ValueError("ft_dim must be a positive multiple of 32")
        if self.num_heads < 1 or self.num_heads > NUM_GRIDS:
            raise ValueError(f"num_heads must be in 1..{NUM_GRIDS}")
        if self.l1_dim <= 0 or self.l2_dim <= 0 or self.l3_dim <= 0 or self.out_dim != 1:
            raise ValueError("invalid hidden or output layer dimensions")
        if self.activation not in ("screlu", "crelu"):
            raise ValueError("activation must be 'screlu' or 'crelu'")

    def head_param_count(self) -> int:
        l1 = self.ft_concat_dim * self.l1_dim + self.l1_dim
        l2 = self.l1_dim * self.l2_dim + self.l2_dim
        l3 = self.l2_dim * self.l3_dim + self.l3_dim
        out = self.l3_dim * self.out_dim + self.out_dim
        return l1 + l2 + l3 + out

    def total_param_count(self, input_dim: int) -> int:
        ft = input_dim * self.ft_dim + self.ft_dim
        return ft + self.num_heads * self.head_param_count()


@dataclass(frozen=True)
class QuantConfig:
    qa: int = 255
    qb: int = 64
    ft_weight_scale: int = 255
    hidden_weight_scale: int = 64
    out_scale: int = 400
    ft_weight_clip: float = 1.98
    hidden_weight_clip: float = 1.98
    ft_dtype: str = "int16"
    hidden_dtype: str = "int8"
    simd_alignment: int = 64


@dataclass(frozen=True)
class LossConfig:
    wdl_lambda: float = 0.5
    eval_power: float = 2.5
    use_huber: bool = False
    huber_delta: float = 0.25
    label_smoothing: float = 0.0
    bce_weight: float = 0.25
    cb_anchor_weight: float = 0.10
    cb_max_scale: float = 2.5
    eval_temperature: float = 1.0
    grid_loss_weights: Tuple[float, ...] = (1.0, 1.0, 1.0)


@dataclass(frozen=True)
class OptimizerConfig:
    name: str = "adamw"
    lr: float = 1e-3
    min_lr: float = 1e-5
    weight_decay: float = 1e-4
    betas: Tuple[float, float] = (0.9, 0.999)
    eps: float = 1e-8
    grad_clip_norm: float = 1.0
    warmup_steps: int = 1000
    scheduler: str = "cosine"


@dataclass(frozen=True)
class TrainConfig:
    batch_size: int = 16384
    epochs: int = 100
    steps_per_epoch: int = 5000
    val_interval: int = 1
    checkpoint_interval: int = 5
    ema_decay: float = 0.999
    amp_dtype: str = "bfloat16"
    seed: int = 20261210
    num_workers: int = 4
    grid_sampling_weights: Tuple[float, float, float] = (0.5, 0.3, 0.2)


@dataclass(frozen=True)
class NN3UConfig:
    version: int = 2
    grids: Tuple[GridSpec, ...] = DEFAULT_GRID_SPECS
    features: FeatureConfig = field(default_factory=FeatureConfig)
    arch: ArchitectureConfig = field(default_factory=ArchitectureConfig)
    quant: QuantConfig = field(default_factory=QuantConfig)
    loss: LossConfig = field(default_factory=LossConfig)
    optimizer: OptimizerConfig = field(default_factory=OptimizerConfig)
    train: TrainConfig = field(default_factory=TrainConfig)

    @classmethod
    def for_grids(
        cls,
        grid_mask: int = ALL_GRIDS_MASK,
        k_scales: Sequence[float] = (588.45, 887.95, 1450.0),
        ft_dim: int = 512,
        l1_dim: int = 32,
        l2_dim: int = 32,
        l3_dim: int = 32,
        activation: str = "screlu",
        use_pairwise_ft: bool = False,
        residual_l2_l3: bool = True,
        use_factorizer: bool = True,
        use_tactical_context: bool = True,
        loss: LossConfig | None = None,
        quant: QuantConfig | None = None,
        optimizer: OptimizerConfig | None = None,
        train: TrainConfig | None = None,
    ) -> "NN3UConfig":
        grids = build_grid_specs(grid_mask=grid_mask, k_scales=k_scales)
        fcfg = FeatureConfig.for_grids(
            grids,
            use_factorizer=use_factorizer,
            use_tactical_context=use_tactical_context,
        )
        acfg = ArchitectureConfig(
            ft_dim=ft_dim,
            num_heads=len(grids),
            l1_dim=l1_dim,
            l2_dim=l2_dim,
            l3_dim=l3_dim,
            activation=activation,
            use_pairwise_ft=use_pairwise_ft,
            residual_l2_l3=residual_l2_l3,
        )
        cfg = cls(
            version=2,
            grids=grids,
            features=fcfg,
            arch=acfg,
            quant=quant if quant is not None else QuantConfig(),
            loss=loss if loss is not None else LossConfig(),
            optimizer=optimizer if optimizer is not None else OptimizerConfig(),
            train=train if train is not None else TrainConfig(),
        )
        cfg.validate()
        return cfg

    @property
    def grid_mask(self) -> int:
        return grid_mask_from_specs(self.grids)

    def full_k_scales(self) -> Tuple[float, float, float]:
        vals = [g.k_scale for g in DEFAULT_GRID_SPECS]
        for g in self.grids:
            vals[g.grid_id] = float(g.k_scale)
        return (vals[0], vals[1], vals[2])

    def validate(self) -> None:
        self.arch.validate()
        if len(self.grids) != self.arch.num_heads:
            raise ValueError("grids length must match arch.num_heads")
        if self.features.num_grids != len(self.grids):
            raise ValueError("features.num_grids must match len(grids)")
        if self.features.grid_mask != self.grid_mask:
            raise ValueError("features.grid_mask must match active grids")
        if self.quant.simd_alignment <= 0 or (self.quant.simd_alignment & (self.quant.simd_alignment - 1)) != 0:
            raise ValueError("simd_alignment must be a power of two")
        if self.loss.eval_temperature <= 0.0:
            raise ValueError("loss.eval_temperature must be > 0")

    def grid_spec(self, head_or_grid_id: int) -> GridSpec:
        for g in self.grids:
            if g.grid_id == head_or_grid_id:
                return g
        if 0 <= head_or_grid_id < len(self.grids):
            return self.grids[head_or_grid_id]
        raise ValueError(f"grid {head_or_grid_id} not active in grid_mask={self.grid_mask:#x}")

    def head_index_for_grid(self, global_grid_id: int) -> int:
        for g in self.grids:
            if g.grid_id == global_grid_id:
                return g.head_idx
        raise ValueError(f"grid_id {global_grid_id} not active in grid_mask={self.grid_mask:#x}")

    def resolve_head_indices(self, specs: Iterable[int | str]) -> Tuple[int, ...]:
        out = []
        for item in specs:
            if isinstance(item, str):
                tok = item.strip().lower()
                if not tok:
                    continue
                gid = GRID_NAME_TO_ID[tok] if tok in GRID_NAME_TO_ID else int(tok)
            else:
                gid = int(item)
            for g in self.grids:
                if g.grid_id == gid:
                    out.append(g.head_idx)
                    break
        return tuple(sorted(set(out)))

    def architecture_hash(self) -> str:
        payload = json.dumps(
            {
                "version": self.version,
                "grid_mask": self.grid_mask,
                "feature_hash": self.features.feature_hash(),
                "input_dim": self.features.primary_dim,
                "ft_dim": self.arch.ft_dim,
                "num_heads": self.arch.num_heads,
                "l1_dim": self.arch.l1_dim,
                "l2_dim": self.arch.l2_dim,
                "l3_dim": self.arch.l3_dim,
                "out_dim": self.arch.out_dim,
                "activation": self.arch.activation,
                "use_pairwise_ft": self.arch.use_pairwise_ft,
                "residual_l2_l3": self.arch.residual_l2_l3,
                "use_tactical_context": self.features.use_tactical_context,
            },
            sort_keys=True,
        ).encode("utf-8")
        return hashlib.sha256(payload).hexdigest()[:16]

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> "NN3UConfig":
        raw_grids = data.get("grids", [asdict(g) for g in DEFAULT_GRID_SPECS])
        grids = []
        for idx, g in enumerate(raw_grids):
            gd = dict(g)
            gd.setdefault("head_idx", idx)
            grids.append(GridSpec(**gd))
        grids_t = tuple(grids)

        feat_raw = dict(data.get("features", {}))
        valid_feat_keys = {
            "grid_mask",
            "total_cells",
            "total_miniboards",
            "num_grids",
            "use_tactical_context",
            "virtual_factorizer_dim",
            "use_factorizer",
            "max_active_features",
            "max_delta_features",
        }
        feat_clean = {k: v for k, v in feat_raw.items() if k in valid_feat_keys}
        if "grid_mask" not in feat_clean:
            feat_clean["grid_mask"] = grid_mask_from_specs(grids_t)
            feat_clean["total_cells"] = sum(g.num_cells for g in grids_t)
            feat_clean["total_miniboards"] = sum(g.num_miniboards for g in grids_t)
            feat_clean["num_grids"] = len(grids_t)
            feat_clean.setdefault("use_tactical_context", int(data.get("version", 1)) >= 2)

        arch_raw = dict(data.get("arch", {}))
        arch_raw.setdefault("num_heads", len(grids_t))

        loss_raw = dict(data.get("loss", {}))
        if "grid_loss_weights" in loss_raw:
            loss_raw["grid_loss_weights"] = tuple(loss_raw["grid_loss_weights"])

        opt_raw = dict(data.get("optimizer", {}))
        if "betas" in opt_raw:
            opt_raw["betas"] = tuple(opt_raw["betas"])

        train_raw = dict(data.get("train", {}))
        if "grid_sampling_weights" in train_raw:
            train_raw["grid_sampling_weights"] = tuple(train_raw["grid_sampling_weights"])

        return cls(
            version=int(data.get("version", 2)),
            grids=grids_t,
            features=FeatureConfig(**feat_clean),
            arch=ArchitectureConfig(**arch_raw),
            quant=QuantConfig(**data.get("quant", {})),
            loss=LossConfig(**loss_raw),
            optimizer=OptimizerConfig(**opt_raw),
            train=TrainConfig(**train_raw),
        )
