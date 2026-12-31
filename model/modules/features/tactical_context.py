from __future__ import annotations

from typing import List

from model.config import FeatureConfig, GridSpec
from model.modules.features.base import FeatureSlice, LINE_MASKS_BY_N, PositionState


class TacticalContextSlice(FeatureSlice):
    def __init__(self, cfg: FeatureConfig) -> None:
        super().__init__(
            name="tactical_context",
            offset=cfg.tactical_offset,
            dim=cfg.tactical_context_dim,
        )
        self.enabled = cfg.use_tactical_context

    def extract(self, state: PositionState, spec: GridSpec, perspective: int) -> List[int]:
        if not self.enabled:
            return []
        own_boards, opp_boards, own_macro, opp_macro = state.perspective_boards(perspective)
        draw_macro = state.macro_draw
        closed_macro = own_macro | opp_macro | draw_macro
        n = spec.n
        n2 = spec.num_miniboards
        lines = LINE_MASKS_BY_N[n]
        need = n - 1
        base = self.offset + spec.head_idx * 20
        indices: List[int] = []

        macro_crit_own = 0
        macro_crit_opp = 0
        dead_own = opp_macro | draw_macro
        dead_opp = own_macro | draw_macro
        for lm in lines:
            if (dead_own & lm) == 0 and (own_macro & lm).bit_count() == need:
                macro_crit_own |= lm & ~own_macro
            if (dead_opp & lm) == 0 and (opp_macro & lm).bit_count() == need:
                macro_crit_opp |= lm & ~opp_macro

        local_own_t_mask = 0
        local_opp_t_mask = 0
        own_t_counts = [0] * n2
        opp_t_counts = [0] * n2
        total_pieces = 0

        for mb in range(n2):
            bx = own_boards[mb]
            bo = opp_boards[mb]
            total_pieces += (bx | bo).bit_count()
            if (closed_macro >> mb) & 1:
                continue
            ot = 0
            pt = 0
            for lm in lines:
                cx = (bx & lm).bit_count()
                co = (bo & lm).bit_count()
                if co == 0 and cx == need:
                    ot += 1
                elif cx == 0 and co == need:
                    pt += 1
            own_t_counts[mb] = ot
            opp_t_counts[mb] = pt
            if ot >= 1:
                local_own_t_mask |= 1 << mb
            if pt >= 1:
                local_opp_t_mask |= 1 << mb

        t = state.target_miniboard
        is_free = not (0 <= t < n2) or bool((closed_macro >> t) & 1)

        if not is_free:
            if own_t_counts[t] >= 1:
                indices.append(base + 0)
                if own_t_counts[t] >= 2:
                    indices.append(base + 1)
            if opp_t_counts[t] >= 1:
                indices.append(base + 2)
                if opp_t_counts[t] >= 2:
                    indices.append(base + 3)
            if (macro_crit_own >> t) & 1:
                indices.append(base + 4)
            if (macro_crit_opp >> t) & 1:
                indices.append(base + 5)

            full_mask = (1 << n2) - 1
            empty_t = full_mask & ~(own_boards[t] | opp_boards[t])
            if empty_t:
                send_closed = empty_t & closed_macro
                send_open = empty_t & ~closed_macro
                if send_closed and send_open:
                    indices.append(base + 6)
                elif send_closed and not send_open:
                    indices.append(base + 7)
        else:
            own_win_boards = local_own_t_mask.bit_count()
            if own_win_boards >= 1:
                indices.append(base + 8)
                if own_win_boards >= 2:
                    indices.append(base + 9)
            if (macro_crit_own & local_own_t_mask) != 0:
                indices.append(base + 10)
            if local_opp_t_mask != 0:
                indices.append(base + 11)

        bucket = min((total_pieces * 8) // spec.num_cells, 7)
        indices.append(base + 12 + bucket)
        return indices
