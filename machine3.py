import threading
import tkinter as tk
from tkinter import messagebox
from PIL import Image, ImageTk
import chess
import chess.engine
from fastapi import FastAPI, Request
import uvicorn
import os
import atexit
import logging
import traceback
import queue
import copy

# =====================
# Basic setup
# =====================
logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")

ui_queue = queue.Queue()         # API -> GUI messages
game_state = {}                  # Simple shared state snapshot
game_state_lock = threading.Lock()
app_instance = None              # Global reference to GUI app instance

# --- SETTINGS ---
STOCKFISH_PATH = "/Users/sivaram/Desktop/stockfish222/original-stockfish/stockfish/stockfish-macos-m1-apple-silicon"
PIECES_FOLDER = "chess.com pieces"   # folder with images like wp.png, wq.png, ...
SQUARE_SIZE = 64
LIGHT_COLOR = "#f0d9b5"
DARK_COLOR = "#b58863"
HIGHLIGHT_COLOR = "#f7ec6e"
MOVE_HIGHLIGHT_COLOR = "#aad751"
AVAILABLE_MOVE_COLOR = "#77dd77"
MAX_MOVES_PER_PLAYER = 6

# Piece values for scoring
PIECE_VALUES = {
    chess.PAWN: 1,
    chess.KNIGHT: 3,
    chess.BISHOP: 3,
    chess.ROOK: 5,
    chess.QUEEN: 9,
}

# =====================
# Engine wrapper (simple, thread-safe)
# =====================
class EngineAdapter:
    def __init__(self, engine_path: str):
        if not os.path.exists(engine_path):
            messagebox.showerror("Engine Error", f"Stockfish not found at: {engine_path}")
            raise FileNotFoundError(engine_path)
        self.engine = chess.engine.SimpleEngine.popen_uci(engine_path)
        self.lock = threading.Lock()

    def play(self, board: chess.Board, depth: int):
        """Ask engine for a move at given depth."""
        with self.lock:
            try:
                limit = chess.engine.Limit(depth=max(1, int(depth)))
                result = self.engine.play(board, limit)
                return result.move
            except Exception as e:
                logging.error(f"EngineAdapter.play error: {e}")
                return None

    def quit(self):
        try:
            self.engine.quit()
        except Exception:
            pass

engine_adapter: EngineAdapter | None = None


def start_engine():
    global engine_adapter
    try:
        if engine_adapter:
            engine_adapter.quit()
        engine_adapter = EngineAdapter(STOCKFISH_PATH)
        logging.info("Stockfish started.")
    except Exception as e:
        logging.error(f"Failed to start Stockfish: {e}")
        engine_adapter = None
        messagebox.showerror("Engine Error", f"Could not start Stockfish.\n\n{e}")

@atexit.register
def cleanup_engine():
    if engine_adapter:
        logging.info("Quitting Stockfish.")
        engine_adapter.quit()

# =====================
# Helpers
# =====================

def sanitize_fen(raw_fen: str) -> str:
    try:
        if not raw_fen or not isinstance(raw_fen, str):
            return chess.STARTING_FEN
        board = chess.Board(raw_fen.strip())
        return board.fen()
    except Exception:
        # Try trim to first 6 fields
        try:
            parts = raw_fen.split()
            if len(parts) >= 6:
                cand = " ".join(parts[:6])
                board = chess.Board(cand)
                return board.fen()
        except Exception:
            pass
        logging.warning("Invalid FEN provided. Using starting position.")
        return chess.STARTING_FEN


def captured_piece_value(board: chess.Board, move: chess.Move) -> int:
    """Return the value of the piece that would be captured by 'move' on 'board'."""
    if not board.is_capture(move):
        return 0
    # Normal capture
    if board.piece_at(move.to_square):
        p = board.piece_at(move.to_square)
        return PIECE_VALUES.get(p.piece_type, 0)
    # En passant capture
    if board.is_en_passant(move):
        to_file = chess.square_file(move.to_square)
        to_rank = chess.square_rank(move.to_square)
        # Captured pawn is one rank behind the landing square
        dir_ = -1 if board.turn == chess.WHITE else 1
        cap_sq = chess.square(to_file, to_rank + dir_)
        p = board.piece_at(cap_sq)
        return PIECE_VALUES.get(p.piece_type, 0) if p else 0
    return 0

def dynamic_depth(remaining_moves: int) -> int:
    return max(1, min(MAX_MOVES_PER_PLAYER, int(remaining_moves)))

# =====================
# GUI Application
# =====================
class ChessMiniApp:
    def __init__(self, root):
        self.root = root
        self.root.title("Chess (Simple)")

        # Game state
        self.board = chess.Board()
        self.user_is_white = True
        self.white_moves_done = 0
        self.black_moves_done = 0
        self.white_score = 0
        self.black_score = 0
        self.selected_square = None
        self.legal_targets = []
        self.last_move = None
        self.move_stack = []
        self.history_index = -1
        self.initial_fen = self.board.fen()

        # UI
        self.setup_gui()
        self.piece_images = self.load_piece_images()
        self.draw_board()
        self.update_info()

        self.root.protocol("WM_DELETE_WINDOW", self.quit)

    # ---------- UI ----------
    def setup_gui(self):
        top = tk.Frame(self.root)
        top.pack(side=tk.TOP, fill=tk.X, padx=6, pady=6)

        tk.Button(top, text="New Game (White)", command=lambda: self.api_new_game(chess.STARTING_FEN, 'w')).pack(side=tk.LEFT)
        tk.Button(top, text="New Game (Black)", command=lambda: self.api_new_game(chess.STARTING_FEN, 'b')).pack(side=tk.LEFT, padx=6)
        tk.Button(top, text="Back", command=self.go_back).pack(side=tk.LEFT, padx=6)       # NEW
        tk.Button(top, text="Forward", command=self.go_forward).pack(side=tk.LEFT)        # NEW
        tk.Button(top, text="Quit", command=self.quit).pack(side=tk.RIGHT)

        self.canvas = tk.Canvas(self.root, width=8*SQUARE_SIZE, height=8*SQUARE_SIZE)
        self.canvas.pack(padx=6, pady=6)
        self.canvas.bind("<Button-1>", self.on_click)

        bottom = tk.Frame(self.root)
        bottom.pack(fill=tk.X, padx=6, pady=6)

        self.status_label = tk.Label(bottom, text="", font=("Helvetica", 12, "bold"))
        self.status_label.pack(anchor="w")

        self.score_label = tk.Label(bottom, text="Scores: W 0 — 0 B", font=("Helvetica", 12))
        self.score_label.pack(anchor="w", pady=2)

        self.moves_label = tk.Label(bottom, text="Moves left: W 6, B 6", font=("Helvetica", 12))
        self.moves_label.pack(anchor="w")

    def load_piece_images(self):
        pieces = {}
        if not os.path.isdir(PIECES_FOLDER):
            logging.warning(f"Pieces folder not found: {PIECES_FOLDER}. Using empty board.")
            return pieces
        resample_mode = Image.Resampling.LANCZOS if hasattr(Image, 'Resampling') else Image.ANTIALIAS
        for color in ['w', 'b']:
            for piece in ['p', 'n', 'b', 'r', 'q', 'k']:
                fn = os.path.join(PIECES_FOLDER, f"{color}{piece}.png")
                try:
                    img = Image.open(fn).resize((SQUARE_SIZE, SQUARE_SIZE), resample_mode)
                    pieces[f"{color}{piece}"] = ImageTk.PhotoImage(img)
                except Exception:
                    logging.warning(f"Missing/invalid piece image: {fn}")
        return pieces

    def draw_board(self):
        self.canvas.delete("all")
        for rank in range(8):
            for file in range(8):
                square = chess.square(file, 7 - rank)
                color = LIGHT_COLOR if (rank + file) % 2 == 0 else DARK_COLOR
                if self.selected_square == square:
                    color = HIGHLIGHT_COLOR
                elif self.last_move and square in (self.last_move.from_square, self.last_move.to_square):
                    color = MOVE_HIGHLIGHT_COLOR
                elif square in self.legal_targets:
                    color = AVAILABLE_MOVE_COLOR
                x0, y0 = file*SQUARE_SIZE, rank*SQUARE_SIZE
                x1, y1 = x0 + SQUARE_SIZE, y0 + SQUARE_SIZE
                self.canvas.create_rectangle(x0, y0, x1, y1, fill=color, outline="")
                piece = self.board.piece_at(square)
                if piece:
                    tag = ('w' if piece.color == chess.WHITE else 'b') + piece.symbol().lower()
                    img = self.piece_images.get(tag)
                    if img:
                        self.canvas.create_image(x0 + SQUARE_SIZE/2, y0 + SQUARE_SIZE/2, image=img)

    # ---------- History Navigation ----------
    def go_back(self):
        if self.history_index > -1:
            self.history_index -= 1
            self.board = chess.Board(self.initial_fen)
            for move in self.move_stack[:self.history_index + 1]:
                self.board.push(move)
            # Highlight the move at this step
            if self.history_index >= 0:
                self.last_move = self.move_stack[self.history_index]
            else:
                self.last_move = None
            self.draw_board()
            self.update_info()

    def go_forward(self):
        if self.history_index < len(self.move_stack) - 1:
            self.history_index += 1
            self.board = chess.Board(self.initial_fen)
            for move in self.move_stack[:self.history_index + 1]:
                self.board.push(move)
            # Highlight the move at this step
            if self.history_index >= 0:
                self.last_move = self.move_stack[self.history_index]
            else:
                self.last_move = None
            self.draw_board()
            self.update_info()

    # ---------- Input ----------
    def on_click(self, event):
        if self.history_index != len(self.move_stack) - 1:
            messagebox.showinfo("History", "Go to the latest move to continue.")
            return
        if self.board.is_game_over():
            return
        if (self.board.turn == chess.WHITE and self.white_moves_done >= MAX_MOVES_PER_PLAYER) or \
           (self.board.turn == chess.BLACK and self.black_moves_done >= MAX_MOVES_PER_PLAYER):
            messagebox.showinfo("Move Limit", "No moves left for this side.")
            return

        file = event.x // SQUARE_SIZE
        rank = event.y // SQUARE_SIZE
        square = chess.square(file, 7 - rank)

        if self.selected_square is None:
            piece = self.board.piece_at(square)
            if piece and piece.color == self.board.turn:
                self.selected_square = square
                self.legal_targets = [m.to_square for m in self.board.legal_moves if m.from_square == square]
                self.draw_board()
        else:
            move = chess.Move(self.selected_square, square)
            if self.board.piece_at(self.selected_square) and \
               self.board.piece_at(self.selected_square).piece_type == chess.PAWN and \
               chess.square_rank(square) in (0, 7):
                move.promotion = chess.QUEEN

            if move in self.board.legal_moves:
                self.perform_move(move)
                self.root.after(100, self.maybe_engine_move)
            self.selected_square = None
            self.legal_targets = []
            self.draw_board()

    # ---------- Core game flow ----------
    def perform_move(self, move: chess.Move):
        gain = captured_piece_value(self.board, move)
        mover = self.board.turn
        self.board.push(move)
        self.last_move = move
        self.move_stack.append(move)
        self.history_index += 1

        if mover == chess.WHITE:
            self.white_moves_done += 1
            self.white_score += gain
        else:
            self.black_moves_done += 1
            self.black_score += gain

        self.draw_board()
        self.update_info()
        self.check_end_conditions()

    def maybe_engine_move(self):
        if self.board.is_game_over():
            return
        is_engine_turn = (self.board.turn == chess.BLACK and self.user_is_white) or \
                         (self.board.turn == chess.WHITE and not self.user_is_white)
        if not is_engine_turn:
            return

        remaining = (MAX_MOVES_PER_PLAYER - self.black_moves_done) if self.board.turn == chess.BLACK else (MAX_MOVES_PER_PLAYER - self.white_moves_done)
        if remaining <= 0:
            self.update_info()
            self.check_end_conditions()
            return

        #depth = 12-(self.black_moves_done+self.white_moves_done)
        depth=15
        #logging.info(f"{self.black_moves_done},{self.white_moves_done} Engine move with depth={depth}")  # NEW: print depth

        def worker():
            try:
                mv = engine_adapter.play(self.board, depth) if engine_adapter else None
                if mv:
                    self.root.after(0, lambda: self.perform_move(mv))
            except Exception as e:
                logging.error(f"Engine move error: {e}")
        threading.Thread(target=worker, daemon=True).start()

    def update_info(self):
        who = "White" if self.board.turn == chess.WHITE else "Black"
        self.status_label.config(text=f"{who} to move")
        self.score_label.config(text=f"Scores: W {self.white_score} — {self.black_score} B")
        wl = MAX_MOVES_PER_PLAYER - self.white_moves_done
        bl = MAX_MOVES_PER_PLAYER - self.black_moves_done
        self.moves_label.config(text=f"Moves left: W {wl}, B {bl}")

        with game_state_lock:
            game_state.update({
                'fen': self.board.fen(),
                'turn': 'white' if self.board.turn == chess.WHITE else 'black',
                'moves_left_white': wl,
                'moves_left_black': bl,
                'white_score': self.white_score,
                'black_score': self.black_score,
                'history': [m.uci() for m in self.move_stack],
                'is_game_over': self.board.is_game_over(),
                'result': self.board.result() if self.board.is_game_over() else '*',
            })

    def check_end_conditions(self):
        if self.board.is_checkmate():
            winner = 'Black' if self.board.turn == chess.WHITE else 'White'
            messagebox.showinfo("Game Over", f"Checkmate! {winner} wins.")
            return

        wl = MAX_MOVES_PER_PLAYER - self.white_moves_done
        bl = MAX_MOVES_PER_PLAYER - self.black_moves_done
        if wl <= 0 and bl <= 0:
            self.declare_points_winner()
        elif self.board.is_game_over():
            self.declare_points_winner()

    def declare_points_winner(self):
        if self.white_score > self.black_score:
            msg = f"Points win: White {self.white_score} — {self.black_score} Black"
        elif self.black_score > self.white_score:
            msg = f"Points win: Black {self.black_score} — {self.white_score} White"
        else:
            msg = f"Draw on points: {self.white_score} — {self.black_score}"
        messagebox.showinfo("Game Over", msg)

    # ---------- API hooks ----------
    def api_new_game(self, fen: str, play_as: str):
        self.board = chess.Board(sanitize_fen(fen))
        self.user_is_white = (play_as.lower() == 'w')
        self.white_moves_done = 0
        self.black_moves_done = 0
        self.white_score = 0
        self.black_score = 0
        self.selected_square = None
        self.legal_targets = []
        self.last_move = None
        self.move_stack = []
        self.history_index = -1
        self.initial_fen = self.board.fen()
        self.draw_board()
        self.update_info()
        self.root.after(150, self.maybe_engine_move)

    def quit(self):
        cleanup_engine()
        self.root.destroy()

# =====================
# FastAPI
# =====================
app = FastAPI()

@app.post("/new-game")
async def new_game(req: Request):
    try:
        data = await req.json()
        fen = data.get("fen", chess.STARTING_FEN)
        play_as = data.get("play_as", "w")
        if play_as not in ("w", "b"):
            return {"status": "error", "reason": "play_as must be 'w' or 'b'"}
        ui_queue.put({"type": "new_game", "fen": fen, "play_as": play_as})
        return {"status": "ok", "message": "New game requested."}
    except Exception:
        logging.error(f"/new-game error: {traceback.format_exc()}")
        return {"status": "error", "reason": "internal error"}

def periodic_ui_refresh():
    global app_instance
    try:
        while not ui_queue.empty():
            msg = ui_queue.get_nowait()
            if not app_instance:
                continue
            if msg.get("type") == "new_game":
                app_instance.api_new_game(msg["fen"], msg["play_as"])
    except Exception as e:
        logging.error(f"UI refresh error: {e}")
    root.after(300, periodic_ui_refresh)

def start_api_server():
    uvicorn.run(app, host="0.0.0.0", port=5677)

# =====================
# Main
# =====================
if __name__ == "__main__":
    threading.Thread(target=start_api_server, daemon=True).start()
    start_engine()
    root = tk.Tk()
    app_instance = ChessMiniApp(root)
    periodic_ui_refresh()
    root.mainloop()
