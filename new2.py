import os
import tkinter as tk
from tkinter import simpledialog, messagebox
from dataclasses import dataclass
from typing import Dict, Optional, List
from PIL import Image, ImageTk
import chess
import copy

# ----------- CONFIG -----------
STOCKFISH_PATH = "/Users/sivaram/Desktop/original-stockfish/stockfish/stockfish-macos-m1-apple-silicon"
PIECES_DIR = "chess.com pieces"
SQUARE_SIZE = 80
ENGINE_MOVE_TIME_MS = 700
SIM_MOVE_TIME_MS = 200  # per simulated move in future check
TOP_MOVE_COUNT = 3
# ------------------------------

# ---- Stockfish wrapper ----
class SF:
    def __init__(self, path: str):
        from stockfish import Stockfish
        self.sf = Stockfish(path, depth=14)
        self.sf.update_engine_parameters({
            "Threads": 2,
            "Hash": 64,
            "Minimum Thinking Time": 30
        })

    def best_move(self, fen: str, time_ms: int) -> Optional[str]:
        self.sf.set_fen_position(fen)
        try:
            if hasattr(self.sf, "get_best_move_time"):
                return self.sf.get_best_move_time(time_ms)
            else:
                return self.sf.get_best_move()
        except Exception:
            return None

    def top_moves(self, fen: str, top_n: int, time_ms: int) -> List[str]:
        self.sf.set_fen_position(fen)
        try:
            if hasattr(self.sf, "get_top_moves"):
                moves = self.sf.get_top_moves(top_n, time_ms)
                return [m["Move"] for m in moves]
            else:
                # fallback: only best move available
                bm = self.best_move(fen, time_ms)
                return [bm] if bm else []
        except Exception:
            return []

# ---- Material scoring ----
PIECE_VALUES = {
    chess.PAWN: 1,
    chess.KNIGHT: 3,
    chess.BISHOP: 3,
    chess.ROOK: 5,
    chess.QUEEN: 9,
    chess.KING: 0,
}
def material_score(board: chess.Board) -> int:
    score = 0
    for pt, val in PIECE_VALUES.items():
        score += val * len(board.pieces(pt, chess.WHITE))
        score -= val * len(board.pieces(pt, chess.BLACK))
    return score

# ---- GUI ----
@dataclass
class ImageCache:
    imgs: Dict[str, ImageTk.PhotoImage]

class ChessApp:
    def __init__(self, root: tk.Tk, start_fen: str):
        self.root = root
        self.root.title("12-Ply Material Match (You = White, SF = Black)")
        self.board = chess.Board(start_fen)
        self.canvas = tk.Canvas(root, width=8*SQUARE_SIZE, height=8*SQUARE_SIZE, bg="#222")
        self.canvas.pack()
        self.images = self.load_piece_images()
        self.sel_square: Optional[int] = None
        self.canvas.bind("<Button-1>", self.on_click)

        try:
            self.engine = SF(STOCKFISH_PATH)
        except Exception as e:
            messagebox.showerror("Stockfish error", f"Failed to initialize Stockfish: {e}")
            raise

        self.total_plies = 12
        self.plies_made = 0

        self.draw()
        if not self.board.turn and not self.board.is_game_over():
            self.root.after(200, self.engine_move)

    def load_piece_images(self) -> ImageCache:
        mapping = {
            'P':'wp.png','N':'wn.png','B':'wb.png','R':'wr.png','Q':'wq.png','K':'wk.png',
            'p':'bp.png','n':'bn.png','b':'bb.png','r':'br.png','q':'bq.png','k':'bk.png'
        }
        imgs = {}
        for sym, fname in mapping.items():
            path = os.path.join(PIECES_DIR, fname)
            if not os.path.isfile(path):
                messagebox.showerror("Missing image", f"Required piece image not found: {path}")
                raise FileNotFoundError(f"Missing piece image: {path}")
            img = Image.open(path).convert("RGBA")
            img = img.resize((SQUARE_SIZE, SQUARE_SIZE), Image.Resampling.LANCZOS)
            imgs[sym] = ImageTk.PhotoImage(img)
        return ImageCache(imgs)

    def draw(self):
        self.canvas.delete("all")
        light, dark = "#EEEED2", "#769656"
        for r in range(8):
            for c in range(8):
                x1, y1 = c*SQUARE_SIZE, r*SQUARE_SIZE
                color = light if (c + (7 - r)) % 2 == 0 else dark
                self.canvas.create_rectangle(x1, y1, x1+SQUARE_SIZE, y1+SQUARE_SIZE, fill=color, outline=color)
                sq = chess.square(c, 7 - r)
                piece = self.board.piece_at(sq)
                if piece:
                    img = self.images.imgs.get(piece.symbol())
                    if img:
                        self.canvas.create_image(x1, y1, anchor="nw", image=img)
        if self.sel_square is not None:
            c = chess.square_file(self.sel_square)
            r = chess.square_rank(self.sel_square)
            canvas_r = 7 - r
            x1, y1 = c*SQUARE_SIZE, canvas_r*SQUARE_SIZE
            self.canvas.create_rectangle(
                x1+2, y1+2, x1+SQUARE_SIZE-2, y1+SQUARE_SIZE-2,
                outline="#ffcc00", width=3
            )

    def on_click(self, ev):
        if self.board.is_game_over() or self.plies_made >= self.total_plies:
            return
        if not self.board.turn:
            return
        file = ev.x // SQUARE_SIZE
        canvas_row = ev.y // SQUARE_SIZE
        rank = 7 - canvas_row
        sq = chess.square(file, rank)

        if self.sel_square is None:
            piece = self.board.piece_at(sq)
            if piece and piece.color == chess.WHITE:
                self.sel_square = sq
        else:
            move = chess.Move(self.sel_square, sq)
            if move not in self.board.legal_moves and (chess.square_rank(sq) in (0,7)):
                move = chess.Move(self.sel_square, sq, promotion=chess.QUEEN)
            if move in self.board.legal_moves:
                self.board.push(move)
                self.plies_made += 1
                self.sel_square = None
                self.draw()
                self.check_end_or_engine()
            else:
                self.sel_square = None
                self.draw()

    def check_end_or_engine(self):
        if self.board.is_game_over() or self.plies_made >= self.total_plies:
            self.finish_match()
            return
        if not self.board.turn:
            self.root.after(120, self.engine_move)

    def simulate_to_end(self, board_copy: chess.Board, plies_done: int) -> int:
        """Simulate until total_plies using Stockfish best moves for both sides."""
        while plies_done < self.total_plies and not board_copy.is_game_over():
            bm = self.engine.best_move(board_copy.fen(), SIM_MOVE_TIME_MS)
            if not bm:
                break
            move = chess.Move.from_uci(bm)
            if move not in board_copy.legal_moves:
                break
            board_copy.push(move)
            plies_done += 1
        return material_score(board_copy)

    def engine_move(self):
        if self.board.is_game_over() or self.plies_made >= self.total_plies:
            self.finish_match()
            return

        # Special check only for Black's 4th and 5th move
        if self.plies_made in (4, 6, 8):
            top_moves = self.engine.top_moves(self.board.fen(), TOP_MOVE_COUNT, ENGINE_MOVE_TIME_MS)
            chosen_move = None
            for mv_str in top_moves:
                try:
                    mv = chess.Move.from_uci(mv_str)
                except:
                    continue
                if mv not in self.board.legal_moves:
                    continue
                sim_board = copy.deepcopy(self.board)
                sim_board.push(mv)
                final_score = self.simulate_to_end(sim_board, self.plies_made + 1)
                if final_score <= 0:  # means Black is not behind in material
                    chosen_move = mv
                    break
            if not chosen_move:
                chosen_move = chess.Move.from_uci(top_moves[0]) if top_moves else next(iter(self.board.legal_moves))
            mv = chosen_move
        else:
            best = self.engine.best_move(self.board.fen(), ENGINE_MOVE_TIME_MS)
            mv = chess.Move.from_uci(best) if best else next(iter(self.board.legal_moves))
            if mv not in self.board.legal_moves:
                mv = next(iter(self.board.legal_moves))

        self.board.push(mv)
        self.plies_made += 1
        self.draw()
        if self.board.is_game_over() or self.plies_made >= self.total_plies:
            self.finish_match()

    def finish_match(self):
        score = material_score(self.board)
        winner = "White" if score > 0 else ("Black" if score < 0 else "Draw")

        def pieces_list(color):
            out = []
            for pt in [chess.QUEEN, chess.ROOK, chess.BISHOP, chess.KNIGHT, chess.PAWN]:
                cnt = len(self.board.pieces(pt, color))
                if cnt:
                    out.append(f"{cnt} x {chess.piece_symbol(pt).upper() if color==chess.WHITE else chess.piece_symbol(pt)}")
            return ", ".join(out) if out else "none"

        msg = (
            f"Final FEN:\n{self.board.fen()}\n\n"
            f"Material (White - Black): {score}\n"
            f"Winner by material: {winner}\n\n"
            f"White pieces: {pieces_list(chess.WHITE)}\n"
            f"Black pieces: {pieces_list(chess.BLACK)}"
        )
        messagebox.showinfo("Match over", msg)

def main():
    root = tk.Tk()
    root.withdraw()
    fen_in = simpledialog.askstring("FEN", "Enter FEN or 'startpos':", initialvalue="startpos")
    fen = chess.STARTING_FEN if not fen_in or fen_in.strip().lower() == "startpos" else fen_in.strip()
    root.deiconify()
    app = ChessApp(root, fen)
    root.mainloop()

if __name__ == "__main__":
    main()
