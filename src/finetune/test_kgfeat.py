"""Synthetic checks for kgfeat (seconds, no data): vectorised inputs == KataGo python reference,
legal mask == Board.would_be_legal minus multi-stone suicide, coordinate round trip."""
from __future__ import annotations

import random
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import kgfeat as K  # noqa: E402
from board import Board  # noqa: E402


def random_game(seed, n_moves=220, pass_prob=0.02, allow_double_pass=False):
    rng = random.Random(seed)
    b = Board(19)
    moves, black = [], []
    pla = Board.BLACK
    last_pass = False
    for _ in range(n_moves):
        legal = [loc for loc in K.LOCS.tolist() if b.would_be_legal(pla, loc) and not b.would_be_suicide(pla, loc)]
        do_pass = (rng.random() < pass_prob or not legal) and (allow_double_pass or not last_pass)
        if do_pass or not legal:
            loc = Board.PASS_LOC
        else:
            # prefer moves next to stones to create fights, captures, ladders and ko
            near = [l for l in legal if any(b.board[l + d] in (1, 2) for d in b.adj)]
            loc = rng.choice(near if near and rng.random() < 0.8 else legal)
        b.play(pla, loc)
        if loc == Board.PASS_LOC:
            moves.append(K.PASS)
        else:
            x, y = b.loc_x(loc), b.loc_y(loc)
            moves.append((18 - y) * 19 + x)
        black.append(pla == Board.BLACK)
        last_pass = loc == Board.PASS_LOC
        pla = 3 - pla
    return np.asarray(moves), np.asarray(black)


def legal_reference(moves, black, t):
    b = Board(19)
    for i in range(t):
        b.play(Board.BLACK if black[i] else Board.WHITE, K.pos_to_loc(K.store_to_pos(int(moves[i]))))
    pla = Board.BLACK if black[t] else Board.WHITE
    out = np.zeros(362, bool)
    for pos, loc in enumerate(K.LOCS.tolist()):
        out[pos] = b.would_be_legal(pla, loc) and not b.would_be_suicide(pla, loc)
    out[361] = True
    return out


def main(n_games=6, n_moves=220):
    assert K.store_to_pos(0) == 18 * 19 and K.store_to_pos(18 * 19) == 0 and K.store_to_pos(361) == 361
    assert K.INVERSE_RANK["9d"] == 1 and K.INVERSE_RANK["1d"] == 9 and K.INVERSE_RANK["1k"] == 10 and K.INVERSE_RANK["20k"] == 29
    row = K.meta_row("3d")
    assert row.shape == (192,) and row[0] == 1 and row[1] == 1 and row[6:13].sum() == 7 and row[13] == 0
    assert row[40:47].sum() == 7 and row[74] == 0.5 and row[79] == 1 and row[75] == 0 and row[151 + 2] == 1
    t0 = time.time()
    n_pos = 0
    ladder_pos = 0
    ko_pos = 0
    for seed in range(n_games):
        moves, black = random_game(seed, n_moves=n_moves)
        rep = K.GameReplay(moves, black, komi=6.5 if seed % 2 else 0.5)
        positions = list(range(len(moves)))
        binp, glob, mv, pb = rep.inputs(positions, check_python_reference=True)
        n_pos += len(positions)
        ladder_pos += int((binp[:, 14].sum(1) > 0).sum())
        ko_pos += int((binp[:, 6].sum(1) > 0).sum())
        assert np.array_equal(mv, [K.store_to_pos(m) for m in moves])
        legal = K.legal_mask_np(binp)
        for t in range(0, len(moves), 7):
            ref = legal_reference(moves, black, t)
            assert np.array_equal(ref, legal[t]), (seed, t, np.nonzero(ref != legal[t]))
        assert all(legal[t, mv[t]] for t in range(len(moves))), "played move flagged illegal"
        # sparse request == dense request rows
        sub = positions[5::17]
        b2, g2, _, _ = rep.inputs(sub)
        assert np.array_equal(b2, binp[sub]) and np.array_equal(g2, glob[sub])
        packed = K.pack_bin(binp)
        assert np.array_equal(K.unpack_bin_np(packed), binp)
    # a game with double passes mid-game: phase flags and history wipe
    moves, black = random_game(99, n_moves=min(120, n_moves), pass_prob=0.15, allow_double_pass=True)
    rep = K.GameReplay(moves, black, komi=6.5)
    binp, glob, _, _ = rep.inputs(range(len(moves)))
    print({"positions_checked": n_pos, "with_ladder": ladder_pos, "with_ko": ko_pos,
           "double_pass_game_pass_flag_positions": int((glob[:, 14] > 0).sum()),
           "seconds": round(time.time() - t0, 2)})


if __name__ == "__main__":
    main(*(int(a) for a in sys.argv[1:3]))
