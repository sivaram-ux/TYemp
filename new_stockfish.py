import sys
import random
import chess
from dataclasses import dataclass, field
from typing import List, Tuple, Optional

# =========================
# Optional Stockfish ordering at root only (safe)
# =========================
USE_STOCKFISH_AT_ROOT = False  # set True if you want a tiny ordering boost
STOCKFISH_PATH = "/absolute/path/to/stockfish"  # set your path if using Stockfish

try:
    if USE_STOCKFISH_AT_ROOT:
        from stockfish import Stockfish
        sf = Stockfish(STOCKFISH_PATH, depth=12)
        sf.update_engine_parameters({"Threads": 2, "Minimum Thinking Time": 20})
    else:
        sf = None
except Exception:
    sf = None
    USE_STOCKFISH_AT_ROOT = False  # disable if init fails

# =========================
# Material scoring
# =========================
PIECE_VALUES = {
    chess.PAWN: 1,
    chess.KNIGHT: 3,
    chess.BISHOP: 3,
    chess.ROOK: 5,
    chess.QUEEN: 9,
    chess.KING: 0,
}

def material_score(board: chess.Board) -> int:
    """Positive => White ahead, Negative => Black ahead."""
    score = 0
    for pt, val in PIECE_VALUES.items():
        score += val * len(board.pieces(pt, chess.WHITE))
        score -= val * len(board.pieces(pt, chess.BLACK))
    return score

# =========================
# "Good capture" test for the very last ply (SEE-lite)
# =========================
def is_good_capture_last_ply(board: chess.Board, move: chess.Move) -> bool:
    """
    Allow capture on last ply only if:
      (1) Immediate material improves for the mover, and
      (2) After opponent's best *immediate* recapture on that target square,
          the mover is not worse than before the capture.
    """
    if not board.is_capture(move):
        return False

    start_score = material_score(board)
    mover = board.turn
    to_sq = move.to_square

    # Make the capture
    board.push(move)
    after_capture = material_score(board)

    # Immediate gain?
    gain_ok = (after_capture - start_score) if mover == chess.WHITE else (start_score - after_capture)
    if gain_ok < 1:
        board.pop()
        return False

    # Check opponent's best recapture on that square (worst for the mover)
    worst_for_mover: Optional[int] = None
    for reply in board.legal_moves:
        if reply.to_square == to_sq and board.is_capture(reply):
            board.push(reply)
            sc = material_score(board)  # White - Black after opponent's recapture
            board.pop()
            if worst_for_mover is None:
                worst_for_mover = sc
            else:
                if mover == chess.WHITE:
                    # Opponent is Black → choose minimal score (worst for White)
                    if sc < worst_for_mover:
                        worst_for_mover = sc
                else:
                    # Opponent is White → choose maximal score (worst for Black)
                    if sc > worst_for_mover:
                        worst_for_mover = sc

    board.pop()  # undo our capture

    # If there is a recapture, ensure we’re not worse than before
    if worst_for_mover is not None:
        if mover == chess.WHITE:
            return worst_for_mover >= start_score
        else:
            return worst_for_mover <= start_score

    # No recapture exists → clearly good
    return True

# =========================
# Fast move ordering
# =========================
def move_order_key(board: chess.Board, move: chess.Move) -> Tuple[int, int, int, int, int]:
    """
    Higher key is better:
      1) Captures first (MVV-LVA)
      2) Promotions
      3) Checks
      4) Small randomness to avoid repeat shuffling lines
    """
    is_cap = board.is_capture(move)

    victim_val = 0
    if is_cap:
        if board.is_en_passant(move):
            victim_val = PIECE_VALUES[chess.PAWN]
        else:
            victim = board.piece_at(move.to_square)
            victim_val = PIECE_VALUES.get(victim.piece_type, 0) if victim else 0

    attacker = board.piece_at(move.from_square)
    attacker_val = PIECE_VALUES.get(attacker.piece_type, 0) if attacker else 0

    mvv_lva_victim = victim_val
    mvv_lva_attacker = -attacker_val

    promo = 1 if move.promotion else 0

    # Check detection (needs push/pop)
    board.push(move)
    gives_check = 1 if board.is_check() else 0
    board.pop()

    jitter = random.randint(0, 1)  # tiny randomness to avoid cycles

    return (int(is_cap), mvv_lva_victim, mvv_lva_attacker, promo, gives_check + jitter)

# =========================
# Beam search core
# =========================
@dataclass(order=True)
class Node:
    sort_score: int
    board: chess.Board = field(compare=False)
    line: List[chess.Move] = field(default_factory=list, compare=False)

def play_12_plies_fast(start_fen: str, beam_width: int = 6) -> dict:
    """
    Plays exactly 12 plies (6 moves each side) using a beam search.
    Keeps only 'beam_width' best continuations each ply → fast (~<2s).
    Final choice = line with best material score (White - Black).
    On last ply, captures must pass is_good_capture_last_ply().
    """
    total_plies = 12
    root = chess.Board(start_fen)
    beam = [Node(material_score(root), root.copy(stack=False), [])]

    # Optional: one-time Stockfish ordering at the root (does NOT use get_legal_moves)
    root_best_move: Optional[chess.Move] = None
    if USE_STOCKFISH_AT_ROOT and sf is not None:
        try:
            sf.set_fen_position(root.fen())
            best = sf.get_best_move()
            if best:
                root_best_move = chess.Move.from_uci(best)
        except Exception:
            root_best_move = None

    for ply in range(total_plies):
        next_beam: List[Node] = []
        last_ply = (ply == total_plies - 1)

        for node in beam:
            b = node.board
            legal_moves = list(b.legal_moves)
            if not legal_moves:
                # Stalemate or checkmate before finishing; just carry forward node
                next_beam.append(node)
                continue

            # Enforce last-ply rule
            if last_ply:
                legal_moves = [mv for mv in legal_moves
                               if (not b.is_capture(mv)) or is_good_capture_last_ply(b, mv)]

            if not legal_moves:
                next_beam.append(node)
                continue

            # Move ordering (prefer SF root move on the very first ply)
            if ply == 0 and root_best_move in legal_moves:
                legal_moves.remove(root_best_move)
                ordered = [root_best_move] + sorted(legal_moves, key=lambda m: move_order_key(b, m), reverse=True)
            else:
                ordered = sorted(legal_moves, key=lambda m: move_order_key(b, m), reverse=True)

            # Limit branching aggressively for speed
            cap = max(4, beam_width)
            for mv in ordered[:cap]:
                nb = b.copy(stack=False)
                nb.push(mv)
                sc = material_score(nb)
                next_beam.append(Node(sc, nb, node.line + [mv]))

        if not next_beam:
            break

        # Keep best 'beam_width' nodes for the side to move next
        next_is_white = next_beam[0].board.turn
        if next_is_white:
            next_beam.sort(key=lambda n: n.sort_score, reverse=True)
        else:
            next_beam.sort(key=lambda n: n.sort_score)
        beam = next_beam[:beam_width]

    # Pick final best by material (White - Black)
    beam.sort(key=lambda n: n.sort_score, reverse=True)
    best = beam[0]
    moves_uci = [m.uci() for m in best.line]
    final_fen = best.board.fen()
    final_material = material_score(best.board)
    winner = "White" if final_material > 0 else ("Black" if final_material < 0 else "Draw")

    return {
        "moves": moves_uci,
        "final_fen": final_fen,
        "final_material_score_white_minus_black": final_material,
        "winner_by_material": winner
    }

# =========================
# CLI / main
# =========================
def main():
    # Accept FEN from command line; support "startpos"
    if len(sys.argv) > 1:
        arg = " ".join(sys.argv[1:]).strip()
        if arg.lower() == "startpos":
            fen = chess.STARTING_FEN
        else:
            fen = arg
    else:
        # default example position
        fen = "2r2bk1/5ppp/8/2qNp3/8/2P3P1/5P1P/Q2R2K1 w - - 0 1"

    result = play_12_plies_fast(fen, beam_width=6)
    print("Moves:", result["moves"])
    print("Final FEN:", result["final_fen"])
    print("Final material (White - Black):", result["final_material_score_white_minus_black"])
    print("Winner:", result["winner_by_material"])

if __name__ == "__main__":
    main()
