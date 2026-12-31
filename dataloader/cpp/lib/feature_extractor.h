#pragma once

#include "uttt_position.h"

#include <algorithm>
#include <array>
#include <bit>
#include <cstdint>
#include <vector>

namespace nn3u::dl {

inline constexpr int VIRTUAL_DIM = 32;
inline constexpr int TACTICAL_DIM_PER_GRID = 20;

inline constexpr int CELL_OFFSET = 0;
inline constexpr int CELL_PERSPECTIVE_DIM = 2 * TOTAL_GRID_CELLS + 2 * TOTAL_GRID_MINIBOARDS;
inline constexpr int TARGET_LOCAL_OFFSET = CELL_OFFSET + 2 * TOTAL_GRID_CELLS;

inline constexpr int MACRO_OFFSET = CELL_PERSPECTIVE_DIM;
inline constexpr int MACRO_BOARD_DIM = 4 * TOTAL_GRID_MINIBOARDS + NUM_GRIDS + NUM_GRIDS + 2 * 9 * NUM_GRIDS;

inline constexpr int THREAT_OFFSET = MACRO_OFFSET + MACRO_BOARD_DIM;
inline constexpr int LINE_THREATS_DIM = 4 * TOTAL_GRID_MINIBOARDS + 2 * TOTAL_GRID_MINIBOARDS + 4 * NUM_GRIDS + 16 * NUM_GRIDS + 2 * NUM_GRIDS + 2 * NUM_GRIDS;

inline constexpr int TACTICAL_OFFSET = THREAT_OFFSET + LINE_THREATS_DIM;
inline constexpr int TACTICAL_CONTEXT_DIM = TACTICAL_DIM_PER_GRID * NUM_GRIDS;

inline constexpr int VIRTUAL_OFFSET = TACTICAL_OFFSET + TACTICAL_CONTEXT_DIM;
inline constexpr int PRIMARY_DIM = VIRTUAL_OFFSET;
inline constexpr int TOTAL_FEATURE_DIM = VIRTUAL_OFFSET + VIRTUAL_DIM;

struct FeatureLayout {
    int active_grid_mask = 0x7;
    bool use_tactical_context = true;
    int num_grids = NUM_GRIDS;
    int total_cells = TOTAL_GRID_CELLS;
    int total_miniboards = TOTAL_GRID_MINIBOARDS;

    std::array<int, NUM_GRIDS> cell_offset{};
    std::array<int, NUM_GRIDS> mb_offset{};
    std::array<int, NUM_GRIDS> head_idx{};

    int cell_perspective_dim = 0;
    int target_local_offset = 0;
    int macro_offset = 0;
    int macro_board_dim = 0;
    int threat_offset = 0;
    int line_threats_dim = 0;
    int tactical_offset = 0;
    int tactical_context_dim = 0;
    int virtual_offset = 0;
    int primary_dim = 0;
    int total_dim = 0;

    static FeatureLayout make(int grid_mask = 0x7, bool use_tactical = true) {
        if (grid_mask <= 0 || (grid_mask & ~0x7) != 0) grid_mask = 0x7;
        FeatureLayout fl{};
        fl.active_grid_mask = grid_mask;
        fl.use_tactical_context = use_tactical;
        fl.num_grids = 0;
        fl.total_cells = 0;
        fl.total_miniboards = 0;
        fl.head_idx.fill(-1);

        for (int g = 0; g < NUM_GRIDS; ++g) {
            if ((grid_mask >> g) & 1) {
                const int n2 = GRID_LAYOUTS[g].n2;
                fl.cell_offset[g] = fl.total_cells;
                fl.mb_offset[g] = fl.total_miniboards;
                fl.head_idx[g] = fl.num_grids;
                fl.total_cells += n2 * n2;
                fl.total_miniboards += n2;
                ++fl.num_grids;
            }
        }

        fl.cell_perspective_dim = 2 * fl.total_cells + 2 * fl.total_miniboards;
        fl.target_local_offset = 2 * fl.total_cells;
        fl.macro_offset = fl.cell_perspective_dim;
        fl.macro_board_dim = 4 * fl.total_miniboards + 20 * fl.num_grids;
        fl.threat_offset = fl.macro_offset + fl.macro_board_dim;
        fl.line_threats_dim = 6 * fl.total_miniboards + 24 * fl.num_grids;
        fl.tactical_offset = fl.threat_offset + fl.line_threats_dim;
        fl.tactical_context_dim = use_tactical ? (TACTICAL_DIM_PER_GRID * fl.num_grids) : 0;
        fl.virtual_offset = fl.tactical_offset + fl.tactical_context_dim;
        fl.primary_dim = fl.virtual_offset;
        fl.total_dim = fl.primary_dim + VIRTUAL_DIM;
        return fl;
    }

    bool is_grid_active(int gid) const noexcept {
        return gid >= 0 && gid < NUM_GRIDS && head_idx[gid] >= 0;
    }
};

inline int cell_role(int idx, int n) {
    int r = idx / n;
    int c = idx % n;
    if ((n & 1) && r == (n / 2) && c == (n / 2)) return 0;
    if ((r == 0 || r == n - 1) && (c == 0 || c == n - 1)) return 1;
    if (r == 0 || r == n - 1 || c == 0 || c == n - 1) return 2;
    return 3;
}

inline void extract_perspective_features(const TrainingSample& s,
                                         int perspective,
                                         bool include_virtual,
                                         const FeatureLayout& fl,
                                         std::vector<int32_t>& out) {
    const int gid = static_cast<int>(s.grid_id);
    if (!fl.is_grid_active(gid)) return;

    const GridLayout& gl = GRID_LAYOUTS[gid];
    const int n = gl.n;
    const int n2 = gl.n2;
    const int h = fl.head_idx[gid];
    const int mb_off = fl.mb_offset[gid];
    const int mbs = fl.total_miniboards;
    const int ng = fl.num_grids;

    const uint32_t* own_boards = (perspective == 0) ? s.x_boards : s.o_boards;
    const uint32_t* opp_boards = (perspective == 0) ? s.o_boards : s.x_boards;
    const uint32_t own_macro = (perspective == 0) ? s.macro_x : s.macro_o;
    const uint32_t opp_macro = (perspective == 0) ? s.macro_o : s.macro_x;
    const uint32_t draw_macro = s.macro_draw;
    const uint32_t closed_macro = own_macro | opp_macro | draw_macro;

    const size_t start_sz = out.size();

    const int base_cell = fl.cell_offset[gid];
    const int opp_base_cell = base_cell + fl.total_cells;
    uint32_t virtual_mask = 0;
    int total_pieces = 0;

    for (int mb = 0; mb < n2; ++mb) {
        const int mb_cell_base = mb * n2;
        const int m_role = include_virtual ? cell_role(mb, n) : 0;

        uint32_t mo = own_boards[mb];
        uint32_t mp = opp_boards[mb];
        total_pieces += std::popcount(mo | mp);

        while (mo) {
            int lc = std::countr_zero(mo);
            out.push_back(base_cell + mb_cell_base + lc);
            if (include_virtual) {
                virtual_mask |= 1u << (m_role * 4 + cell_role(lc, n));
            }
            mo &= mo - 1u;
        }

        while (mp) {
            int lc = std::countr_zero(mp);
            out.push_back(opp_base_cell + mb_cell_base + lc);
            if (include_virtual) {
                virtual_mask |= 1u << (16 + m_role * 4 + cell_role(lc, n));
            }
            mp &= mp - 1u;
        }
    }

    if (s.target < static_cast<uint8_t>(n2)) {
        const int t = static_cast<int>(s.target);
        const int t_own_base = fl.target_local_offset + mb_off;
        const int t_opp_base = t_own_base + mbs;
        uint32_t mo = own_boards[t];
        while (mo) {
            int lc = std::countr_zero(mo);
            out.push_back(t_own_base + lc);
            mo &= mo - 1u;
        }
        uint32_t mp = opp_boards[t];
        while (mp) {
            int lc = std::countr_zero(mp);
            out.push_back(t_opp_base + lc);
            mp &= mp - 1u;
        }
    }

    const int own_won_base = fl.macro_offset;
    const int opp_won_base = own_won_base + mbs;
    const int draw_base = opp_won_base + mbs;
    const int target_base = draw_base + mbs;
    const int free_move_base = target_base + mbs;
    const int grid_id_base = free_move_base + ng;
    const int own_count_base = grid_id_base + ng;
    const int opp_count_base = own_count_base + 9 * ng;

    uint32_t m = own_macro;
    while (m) {
        out.push_back(own_won_base + mb_off + std::countr_zero(m));
        m &= m - 1u;
    }
    m = opp_macro;
    while (m) {
        out.push_back(opp_won_base + mb_off + std::countr_zero(m));
        m &= m - 1u;
    }
    m = draw_macro;
    while (m) {
        out.push_back(draw_base + mb_off + std::countr_zero(m));
        m &= m - 1u;
    }

    if (s.target < static_cast<uint8_t>(n2)) {
        out.push_back(target_base + mb_off + static_cast<int>(s.target));
    } else {
        out.push_back(free_move_base + h);
    }
    out.push_back(grid_id_base + h);

    int own_cnt = std::min(std::popcount(own_macro), 8);
    int opp_cnt = std::min(std::popcount(opp_macro), 8);
    out.push_back(own_count_base + h * 9 + own_cnt);
    out.push_back(opp_count_base + h * 9 + opp_cnt);

    const int local_own_t1_base = fl.threat_offset;
    const int local_own_fork_base = local_own_t1_base + mbs;
    const int local_opp_t1_base = local_own_fork_base + mbs;
    const int local_opp_fork_base = local_opp_t1_base + mbs;
    const int local_own_dom_base = local_opp_fork_base + mbs;
    const int local_opp_dom_base = local_own_dom_base + mbs;
    const int macro_threat_base = local_opp_dom_base + mbs;
    const int macro_live_base = macro_threat_base + 4 * ng;
    const int macro_imminent_base = macro_live_base + 16 * ng;
    const int uncontested_base = macro_imminent_base + 2 * ng;

    const auto& lines = get_line_table().lines[gid];
    const int need = n - 1;
    uint32_t local_own_threat_mask = 0;
    uint32_t local_opp_threat_mask = 0;
    int own_t_counts[25] = {};
    int opp_t_counts[25] = {};

    for (int mb = 0; mb < n2; ++mb) {
        if ((closed_macro >> mb) & 1u) continue;
        uint32_t bx = own_boards[mb];
        uint32_t bo = opp_boards[mb];
        int own_t = 0;
        int opp_t = 0;
        int own_live = 0;
        int opp_live = 0;
        for (uint32_t lm : lines) {
            int cx = std::popcount(bx & lm);
            int co = std::popcount(bo & lm);
            if (co == 0) {
                if (cx > 0) ++own_live;
                if (cx == need) ++own_t;
            } else if (cx == 0) {
                ++opp_live;
                if (co == need) ++opp_t;
            }
        }
        own_t_counts[mb] = own_t;
        opp_t_counts[mb] = opp_t;
        if (own_t >= 1) {
            out.push_back(local_own_t1_base + mb_off + mb);
            local_own_threat_mask |= 1u << mb;
            if (own_t >= 2) out.push_back(local_own_fork_base + mb_off + mb);
        }
        if (opp_t >= 1) {
            out.push_back(local_opp_t1_base + mb_off + mb);
            local_opp_threat_mask |= 1u << mb;
            if (opp_t >= 2) out.push_back(local_opp_fork_base + mb_off + mb);
        }
        if (own_live > opp_live) {
            out.push_back(local_own_dom_base + mb_off + mb);
        } else if (opp_live > own_live) {
            out.push_back(local_opp_dom_base + mb_off + mb);
        }
    }

    int macro_own_t = 0;
    int macro_opp_t = 0;
    int macro_own_live = 0;
    int macro_opp_live = 0;
    bool own_imminent = false;
    bool opp_imminent = false;
    uint32_t macro_crit_own = 0;
    uint32_t macro_crit_opp = 0;
    const uint32_t dead_for_own = opp_macro | draw_macro;
    const uint32_t dead_for_opp = own_macro | draw_macro;

    for (uint32_t lm : lines) {
        if ((dead_for_own & lm) == 0u) {
            int cx = std::popcount(own_macro & lm);
            if (cx > 0) ++macro_own_live;
            if (cx == need) {
                ++macro_own_t;
                uint32_t rem = lm & ~own_macro;
                macro_crit_own |= rem;
                if ((rem & local_own_threat_mask) != 0u) own_imminent = true;
            }
        }
        if ((dead_for_opp & lm) == 0u) {
            int co = std::popcount(opp_macro & lm);
            if (co > 0) ++macro_opp_live;
            if (co == need) {
                ++macro_opp_t;
                uint32_t rem = lm & ~opp_macro;
                macro_crit_opp |= rem;
                if ((rem & local_opp_threat_mask) != 0u) opp_imminent = true;
            }
        }
    }

    if (macro_own_t >= 1) {
        out.push_back(macro_threat_base + h * 4 + 0);
        if (macro_own_t >= 2) out.push_back(macro_threat_base + h * 4 + 1);
    }
    if (macro_opp_t >= 1) {
        out.push_back(macro_threat_base + h * 4 + 2);
        if (macro_opp_t >= 2) out.push_back(macro_threat_base + h * 4 + 3);
    }

    out.push_back(macro_live_base + h * 16 + std::min(macro_own_live, 7));
    out.push_back(macro_live_base + h * 16 + 8 + std::min(macro_opp_live, 7));

    if (own_imminent) out.push_back(macro_imminent_base + h * 2 + 0);
    if (opp_imminent) out.push_back(macro_imminent_base + h * 2 + 1);

    int own_won_total = std::popcount(own_macro);
    int opp_won_total = std::popcount(opp_macro);
    if (own_won_total >= 2 && opp_won_total == 0) {
        out.push_back(uncontested_base + h * 2 + 0);
    } else if (opp_won_total >= 2 && own_won_total == 0) {
        out.push_back(uncontested_base + h * 2 + 1);
    }

    if (fl.use_tactical_context) {
        const int t_base = fl.tactical_offset + h * TACTICAL_DIM_PER_GRID;
        const bool is_free = (s.target >= static_cast<uint8_t>(n2)) ||
                             (((closed_macro >> s.target) & 1u) != 0u);
        if (!is_free) {
            const int t = static_cast<int>(s.target);
            if (own_t_counts[t] >= 1) {
                out.push_back(t_base + 0);
                if (own_t_counts[t] >= 2) out.push_back(t_base + 1);
            }
            if (opp_t_counts[t] >= 1) {
                out.push_back(t_base + 2);
                if (opp_t_counts[t] >= 2) out.push_back(t_base + 3);
            }
            if ((macro_crit_own >> t) & 1u) out.push_back(t_base + 4);
            if ((macro_crit_opp >> t) & 1u) out.push_back(t_base + 5);

            const uint32_t full_mask = (n2 == 32) ? 0xFFFFFFFFu : ((1u << n2) - 1u);
            const uint32_t empty_t = full_mask & ~(own_boards[t] | opp_boards[t]);
            if (empty_t) {
                const uint32_t send_closed = empty_t & closed_macro;
                const uint32_t send_open = empty_t & ~closed_macro;
                if (send_closed && send_open) {
                    out.push_back(t_base + 6);
                } else if (send_closed && !send_open) {
                    out.push_back(t_base + 7);
                }
            }
        } else {
            const int own_win_boards = std::popcount(local_own_threat_mask);
            if (own_win_boards >= 1) {
                out.push_back(t_base + 8);
                if (own_win_boards >= 2) out.push_back(t_base + 9);
            }
            if ((macro_crit_own & local_own_threat_mask) != 0u) out.push_back(t_base + 10);
            if (local_opp_threat_mask != 0u) out.push_back(t_base + 11);
        }

        const int num_cells = n2 * n2;
        const int bucket = std::min((total_pieces * 8) / num_cells, 7);
        out.push_back(t_base + 12 + bucket);
    }

    if (include_virtual) {
        while (virtual_mask) {
            int bit = std::countr_zero(virtual_mask);
            out.push_back(fl.virtual_offset + bit);
            virtual_mask &= virtual_mask - 1u;
        }
    }

    std::sort(out.begin() + static_cast<std::ptrdiff_t>(start_sz), out.end());
}

inline void extract_perspective_features(const TrainingSample& s,
                                         int perspective,
                                         bool include_virtual,
                                         std::vector<int32_t>& out) {
    static const FeatureLayout kDefaultLayout = FeatureLayout::make(0x7, true);
    extract_perspective_features(s, perspective, include_virtual, kDefaultLayout, out);
}

}
