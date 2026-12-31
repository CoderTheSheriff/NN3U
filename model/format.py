from __future__ import annotations

from dataclasses import dataclass
import struct
from typing import Tuple

from model.config import (
    ALL_GRIDS_MASK,
    DEFAULT_GRID_SPECS,
    NUM_GRIDS,
    NN3UConfig,
    FeatureConfig,
    ArchitectureConfig,
    QuantConfig,
    LossConfig,
    build_grid_specs,
)


NN3U_MAGIC = b"NN3U"
NN3U_HEADER_SIZE = 128

FLAG_SCRELU = 1 << 0
FLAG_PAIRWISE_FT = 1 << 1
FLAG_RESIDUAL_L2_L3 = 1 << 2
FLAG_TACTICAL_CONTEXT = 1 << 3

# 128 bytes total: v2 uses 17 bytes of the old 56-byte padding for grid_mask, k_scales[3], eval_temperature
HEADER_STRUCT = struct.Struct("<4sIIIHHHHHHIII16s16sB3ff39s")


@dataclass(frozen=True)
class NN3UHeader:
    magic: bytes
    version: int
    feature_hash: int
    flags: int
    primary_dim: int
    ft_dim: int
    num_heads: int
    l1_dim: int
    l2_dim: int
    l3_dim: int
    qa: int
    qb: int
    out_scale: int
    arch_hash: bytes
    payload_sha256_prefix: bytes
    grid_mask: int = ALL_GRIDS_MASK
    k_scales: Tuple[float, float, float] = (588.45, 887.95, 1450.0)
    eval_temperature: float = 1.0

    @classmethod
    def from_config(cls, cfg: NN3UConfig, payload_sha256_prefix: bytes) -> "NN3UHeader":
        flags = 0
        if cfg.arch.activation == "screlu":
            flags |= FLAG_SCRELU
        if cfg.arch.use_pairwise_ft:
            flags |= FLAG_PAIRWISE_FT
        if cfg.arch.residual_l2_l3:
            flags |= FLAG_RESIDUAL_L2_L3
        if cfg.features.use_tactical_context:
            flags |= FLAG_TACTICAL_CONTEXT
        return cls(
            magic=NN3U_MAGIC,
            version=cfg.version,
            feature_hash=cfg.features.feature_hash(),
            flags=flags,
            primary_dim=cfg.features.primary_dim,
            ft_dim=cfg.arch.ft_dim,
            num_heads=cfg.arch.num_heads,
            l1_dim=cfg.arch.l1_dim,
            l2_dim=cfg.arch.l2_dim,
            l3_dim=cfg.arch.l3_dim,
            qa=cfg.quant.qa,
            qb=cfg.quant.qb,
            out_scale=cfg.quant.out_scale,
            arch_hash=cfg.architecture_hash().encode("ascii")[:16].ljust(16, b"\x00"),
            payload_sha256_prefix=payload_sha256_prefix[:16].ljust(16, b"\x00"),
            grid_mask=cfg.grid_mask,
            k_scales=cfg.full_k_scales(),
            eval_temperature=float(cfg.loss.eval_temperature),
        )

    def pack(self) -> bytes:
        packed = HEADER_STRUCT.pack(
            self.magic,
            self.version,
            self.feature_hash,
            self.flags,
            self.primary_dim,
            self.ft_dim,
            self.num_heads,
            self.l1_dim,
            self.l2_dim,
            self.l3_dim,
            self.qa,
            self.qb,
            self.out_scale,
            self.arch_hash,
            self.payload_sha256_prefix,
            self.grid_mask,
            float(self.k_scales[0]),
            float(self.k_scales[1]),
            float(self.k_scales[2]),
            float(self.eval_temperature),
            b"\x00" * 39,
        )
        if len(packed) != NN3U_HEADER_SIZE:
            raise ValueError("packed header size mismatch")
        return packed

    @classmethod
    def unpack(cls, data: bytes) -> "NN3UHeader":
        if len(data) < NN3U_HEADER_SIZE:
            raise ValueError("header buffer too small")
        fields = HEADER_STRUCT.unpack(data[:NN3U_HEADER_SIZE])
        version = int(fields[1])
        if version <= 1:
            gmask = ALL_GRIDS_MASK
            k_scales = tuple(g.k_scale for g in DEFAULT_GRID_SPECS)
            temp = 1.0
        else:
            gmask = int(fields[15]) or ALL_GRIDS_MASK
            k_scales = (
                float(fields[16]) if fields[16] > 0.0 else DEFAULT_GRID_SPECS[0].k_scale,
                float(fields[17]) if fields[17] > 0.0 else DEFAULT_GRID_SPECS[1].k_scale,
                float(fields[18]) if fields[18] > 0.0 else DEFAULT_GRID_SPECS[2].k_scale,
            )
            temp = float(fields[19]) if fields[19] > 0.0 else 1.0

        hdr = cls(
            magic=fields[0],
            version=version,
            feature_hash=fields[2],
            flags=fields[3],
            primary_dim=fields[4],
            ft_dim=fields[5],
            num_heads=fields[6],
            l1_dim=fields[7],
            l2_dim=fields[8],
            l3_dim=fields[9],
            qa=fields[10],
            qb=fields[11],
            out_scale=fields[12],
            arch_hash=fields[13],
            payload_sha256_prefix=fields[14],
            grid_mask=gmask,
            k_scales=k_scales,
            eval_temperature=temp,
        )
        hdr.validate()
        return hdr

    def active_grid_ids(self) -> Tuple[int, ...]:
        return tuple(g for g in range(NUM_GRIDS) if (self.grid_mask >> g) & 1)

    def head_index_for_grid(self, global_grid_id: int) -> int:
        idx = 0
        for g in range(NUM_GRIDS):
            if (self.grid_mask >> g) & 1:
                if g == global_grid_id:
                    return idx
                idx += 1
        raise ValueError(f"grid_id {global_grid_id} not present in grid_mask={self.grid_mask:#x}")

    def to_model_config(self) -> NN3UConfig:
        grids = build_grid_specs(self.grid_mask, self.k_scales)
        use_tactical = bool(self.flags & FLAG_TACTICAL_CONTEXT)
        fcfg = FeatureConfig.for_grids(
            grids,
            use_factorizer=False,
            use_tactical_context=use_tactical,
        )
        acfg = ArchitectureConfig(
            ft_dim=self.ft_dim,
            num_heads=self.num_heads,
            l1_dim=self.l1_dim,
            l2_dim=self.l2_dim,
            l3_dim=self.l3_dim,
            activation="screlu" if (self.flags & FLAG_SCRELU) else "crelu",
            use_pairwise_ft=bool(self.flags & FLAG_PAIRWISE_FT),
            residual_l2_l3=bool(self.flags & FLAG_RESIDUAL_L2_L3),
        )
        qcfg = QuantConfig(qa=self.qa, qb=self.qb, out_scale=self.out_scale)
        lcfg = LossConfig(eval_temperature=self.eval_temperature)
        return NN3UConfig(
            version=self.version,
            grids=grids,
            features=fcfg,
            arch=acfg,
            quant=qcfg,
            loss=lcfg,
        )

    def validate(self) -> None:
        if self.magic != NN3U_MAGIC:
            raise ValueError("invalid NN3U magic header")
        if self.grid_mask <= 0 or (self.grid_mask & ~ALL_GRIDS_MASK) != 0:
            raise ValueError(f"invalid grid_mask in NN3U header: {self.grid_mask}")
        active_cnt = bin(self.grid_mask).count("1")
        if self.num_heads < 1 or self.num_heads > NUM_GRIDS or self.num_heads != active_cnt:
            raise ValueError(f"num_heads ({self.num_heads}) does not match grid_mask ({self.grid_mask:#x})")
        if self.ft_dim == 0 or (self.ft_dim % 32) != 0:
            raise ValueError("invalid ft_dim in NN3U header")
