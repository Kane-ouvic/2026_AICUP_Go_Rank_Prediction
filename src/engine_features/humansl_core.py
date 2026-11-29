"""KataGo analysis-engine helpers for HumanSL-only (-model humanv0)."""

from __future__ import annotations

import math
import re
from typing import Any, Iterable, List, Optional, Sequence, Tuple, Union

GTP_COLUMNS = "ABCDEFGHJKLMNOPQRST"
_COL_INDEX = {c: i for i, c in enumerate(GTP_COLUMNS)}
_PASS_TOKENS = {None, "pass", "PASS", "Pass"}
_COLOR = {"B", "W"}
_PROFILE_RE = re.compile(r"^rank_(?:(?:[1-9]|1[0-9]|20)k|[1-9]d)$")
_BOARD = 19
_POLICY_LEN = _BOARD * _BOARD + 1
_LEGAL_MASS_TOL = 1e-3
_LOG_FLOOR = 1e-30


def _require_int(value: Any, name: str) -> int:
    if isinstance(value, bool) or not isinstance(value, int):
        raise ValueError(f"{name} must be an int")
    return value


def _require_color(value: Any, name: str = "color") -> str:
    if value not in _COLOR:
        raise ValueError(f"{name} must be 'B' or 'W'")
    return value


def _is_pass(gtp: Any) -> bool:
    return gtp in _PASS_TOKENS or (isinstance(gtp, str) and gtp.lower() == "pass")


def _validate_gtp(gtp: Any, size: int = _BOARD, *, allow_pass: bool = True) -> Optional[str]:
    if _is_pass(gtp):
        if not allow_pass:
            raise ValueError("pass not allowed")
        return None
    if not isinstance(gtp, str) or len(gtp) < 2:
        raise ValueError(f"malformed GTP coordinate: {gtp!r}")
    col, row_s = gtp[0].upper(), gtp[1:]
    if col not in _COL_INDEX:
        raise ValueError(f"unknown GTP column: {gtp!r}")
    try:
        row = int(row_s)
    except (TypeError, ValueError) as exc:
        raise ValueError(f"malformed GTP row: {gtp!r}") from exc
    if isinstance(row_s, str) and (row_s != str(row) or row_s.startswith("+")):
        # reject "01", "+3", etc. as malformed
        if row_s != str(row):
            raise ValueError(f"malformed GTP row: {gtp!r}")
    if not (1 <= row <= size):
        raise ValueError(f"GTP row out of range: {gtp!r}")
    return f"{col}{row}"


def _gtp_to_policy_index(gtp: Any, size: int = _BOARD) -> int:
    if _is_pass(gtp):
        return size * size
    normalized = _validate_gtp(gtp, size=size, allow_pass=False)
    assert normalized is not None
    x = _COL_INDEX[normalized[0]]
    row = int(normalized[1:])
    y = size - row  # top row (GTP size) -> y=0
    return y * size + x


def _validate_move_pair(move: Any, *, name: str = "move") -> Tuple[str, Optional[str]]:
    if not isinstance(move, (list, tuple)) or len(move) != 2:
        raise ValueError(f"malformed {name}: expected [color, gtp]")
    color = _require_color(move[0], f"{name} color")
    gtp = _validate_gtp(move[1])
    return color, gtp


def _validate_profile(profile: Any) -> str:
    if not isinstance(profile, str) or not _PROFILE_RE.match(profile):
        raise ValueError(
            "profile must be rank_20k..rank_1k or rank_1d..rank_9d"
        )
    return profile


def sgf_xy_to_gtp(
    x: Optional[int], y: Optional[int], size: int = _BOARD
) -> Optional[str]:
    """SGF (0,0)=top-left → GTP; None coordinate means pass."""
    if (x is None) != (y is None):
        raise ValueError("both coordinates must be None for pass")
    if x is None:
        return "pass"
    size = _require_int(size, "size")
    if size < 1 or size > len(GTP_COLUMNS):
        raise ValueError("size out of supported range")
    x = _require_int(x, "x")
    y = _require_int(y, "y")
    if not (0 <= x < size and 0 <= y < size):
        raise ValueError("SGF coordinate out of range")
    return f"{GTP_COLUMNS[x]}{size - y}"


def _evenly_spaced(eligible: Sequence[int], k: int) -> List[int]:
    n = len(eligible)
    if n == 0 or k == 0:
        return []
    if k == 1:
        return [eligible[(n-1)//2]]
    if n <= k:
        return list(eligible)
    used = set()
    chosen_idx: List[int] = []
    for j in range(k):
        idx = int(round(j * (n - 1) / (k - 1)))
        if idx in used:
            found = None
            for delta in range(1, n):
                for cand in (idx - delta, idx + delta):
                    if 0 <= cand < n and cand not in used:
                        found = cand
                        break
                if found is not None:
                    break
            if found is None:
                break
            idx = found
        used.add(idx)
        chosen_idx.append(idx)
    return [eligible[i] for i in sorted(chosen_idx)]


def choose_turns(
    moves: Sequence[Any],
    target_color: Any,
    max_positions: int = 16,
    min_turn: int = 20,
    max_turn: int = 200,
) -> List[int]:
    """
    Deterministic evenly spaced AnalyzeTurn indices for target_color.
    Turn t = board position BEFORE moves[t].
    """
    target_color = _require_color(target_color, "target_color")
    max_positions = _require_int(max_positions, "max_positions")
    min_turn = _require_int(min_turn, "min_turn")
    max_turn = _require_int(max_turn, "max_turn")
    if min_turn < 0 or max_turn <= min_turn:
        raise ValueError("invalid turn interval")
    if max_positions < 0:
        raise ValueError("max_positions must be >= 0")
    if not isinstance(moves, Sequence) or isinstance(moves, (str, bytes)):
        raise ValueError("moves must be a sequence")

    eligible: List[int] = []
    for t, raw in enumerate(moves):
        color, gtp = _validate_move_pair(raw, name=f"moves[{t}]")
        if t < min_turn or t >= max_turn:
            continue
        if color == target_color and gtp is not None:
            eligible.append(t)
    return _evenly_spaced(eligible, max_positions)


def build_request(
    game_id: Any,
    moves: Sequence[Any],
    turns: Sequence[Any],
    profile: Any,
    komi: float = 6.5,
    rules: str = "japanese",
    initial_stones: Optional[Sequence[Any]] = None,
) -> dict:
    """Build a HumanSL-only KataGo analysis JSON request (maxVisits=1)."""
    if not isinstance(game_id, str) or not game_id:
        raise ValueError("game_id must be a non-empty str")
    profile = _validate_profile(profile)
    if not isinstance(rules, str) or not rules:
        raise ValueError("rules must be a non-empty str")
    if isinstance(komi, bool) or not isinstance(komi, (int, float)):
        raise ValueError("komi must be a number")
    if not math.isfinite(komi) or not (-400 <= komi <= 400) or komi*2!=int(komi*2):
        raise ValueError("invalid komi")
    if not isinstance(moves, Sequence) or isinstance(moves, (str, bytes)):
        raise ValueError("moves must be a sequence")
    if not isinstance(turns, Sequence) or isinstance(turns, (str, bytes)):
        raise ValueError("turns must be a sequence")
    if len(moves) == 0:
        raise ValueError("moves must be non-empty to infer initialPlayer")

    parsed_moves: List[List[Union[str, None]]] = []
    for i, raw in enumerate(moves):
        color, gtp = _validate_move_pair(raw, name=f"moves[{i}]")
        parsed_moves.append([color, "pass" if gtp is None else gtp])

    parsed_turns: List[int] = []
    seen = set()
    for i, t in enumerate(turns):
        t_int = _require_int(t, f"turns[{i}]")
        if t_int < 0 or t_int > len(parsed_moves):
            # t == len(moves) would be after last move; AnalyzeTurn before moves[t]
            # requires 0 <= t < len(moves) for a played move, but engine may allow
            # t == len(moves) for final position. Spec: board BEFORE moves[t] ⇒
            # valid t in [0, len(moves)].
            if t_int < 0 or t_int > len(parsed_moves):
                raise ValueError(f"turn out of range: {t_int}")
        if t_int == len(parsed_moves):
            raise ValueError(f"turn out of range for BEFORE moves[t]: {t_int}")
        if t_int in seen:
            raise ValueError(f"duplicate turn: {t_int}")
        seen.add(t_int)
        parsed_turns.append(t_int)
    parsed_turns.sort()

    req: dict = {
        "id": f"{game_id}|{profile}",
        "moves": parsed_moves,
        "analyzeTurns": parsed_turns,
        "includePolicy": True,
        "maxVisits": 1,
        "boardXSize": _BOARD,
        "boardYSize": _BOARD,
        "rules": rules,
        "komi": float(komi),
        "initialPlayer": parsed_moves[0][0],
        "overrideSettings": {
            "humanSLProfile": profile,
            "ignorePreRootHistory": False,
            "rootNumSymmetriesToSample": 1,
        },
    }

    if initial_stones is not None:
        if not isinstance(initial_stones, Sequence) or isinstance(
            initial_stones, (str, bytes)
        ):
            raise ValueError("initial_stones must be a sequence")
        stones: List[List[Union[str, None]]] = []
        occupied = set()
        for i, raw in enumerate(initial_stones):
            color, gtp = _validate_move_pair(raw, name=f"initial_stones[{i}]")
            if gtp is None:
                raise ValueError("initial_stones cannot contain pass")
            if gtp in occupied:
                raise ValueError(f"duplicate initial stone at {gtp}")
            occupied.add(gtp)
            stones.append([color, gtp])
        req["initialStones"] = stones

    return req


def _require_finite_policy(policy: Any) -> List[float]:
    if not isinstance(policy, list) or len(policy) != _POLICY_LEN:
        raise ValueError(f"policy must be a list of length {_POLICY_LEN}")
    out: List[float] = []
    for i, p in enumerate(policy):
        if isinstance(p, bool) or not isinstance(p, (int, float)):
            raise ValueError(f"policy[{i}] is not numeric")
        fp = float(p)
        if not math.isfinite(fp):
            raise ValueError(f"policy[{i}] is not finite")
        out.append(fp)
    return out


def played_move_logprob(
    response: Any,
    expected_id: Any,
    turn: Any,
    moves: Sequence[Any],
    field: str = "policy",
) -> float:
    """
    Natural log of HumanSL policy mass on the move actually played at `turn`.
    Accepts only final (isDuringSearch=False) responses; does not normalize.
    """
    if not isinstance(response, dict):
        raise ValueError("response must be a dict")
    if not isinstance(expected_id, str):
        raise ValueError("expected_id must be str")
    turn_i = _require_int(turn, "turn")
    if not isinstance(field, str) or not field:
        raise ValueError("field must be a non-empty str")
    if not isinstance(moves, Sequence) or isinstance(moves, (str, bytes)):
        raise ValueError("moves must be a sequence")
    if turn_i < 0 or turn_i >= len(moves):
        raise ValueError("turn out of range for moves")

    for bad_key in ("error", "warning", "noResults"):
        if bad_key in response and response[bad_key]:
            raise ValueError(f"response contains {bad_key}")

    if response.get("isDuringSearch") is not False:
        raise ValueError("only final isDuringSearch=False responses accepted")
    if response.get("id") != expected_id:
        raise ValueError("response id mismatch")
    if type(response.get("turnNumber")) is not int or response.get("turnNumber") != turn_i:
        raise ValueError("response turnNumber mismatch")

    root = response.get("rootInfo")
    if not isinstance(root, dict):
        raise ValueError("missing rootInfo")
    played_color, played_gtp = _validate_move_pair(
        moves[turn_i], name=f"moves[{turn_i}]"
    )
    if root.get("currentPlayer") != played_color:
        raise ValueError("rootInfo.currentPlayer mismatch")

    if field not in response:
        raise ValueError(f"missing policy field {field!r}")
    policy = _require_finite_policy(response[field])

    positive_mass = sum(p for p in policy if p > 0.0)
    if abs(positive_mass - 1.0) > _LEGAL_MASS_TOL:
        raise ValueError("positive legal policy mass != 1 within tolerance")

    idx = _gtp_to_policy_index(played_gtp)
    p_played = policy[idx]
    if p_played < 0.0:
        raise ValueError("played move has illegal (negative) policy mass")

    return math.log(max(p_played, _LOG_FLOOR))
