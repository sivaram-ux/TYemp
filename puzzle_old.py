import threading
import tkinter as tk
from tkinter import messagebox
from PIL import Image, ImageTk
import chess, chess.engine
from fastapi import FastAPI, Request
import uvicorn
import os
import atexit
import logging
import traceback
import queue

ui_queue = queue.Queue()
# ===== SETTINGS =====
STOCKFISH_PATH = "/Users/sivaram/Desktop/original-stockfish/stockfish/stockfish-macos-m1-apple-silicon"
PIECES_FOLDER = "chess.com pieces"
SQUARE_SIZE = 64
LIGHT_COLOR = "#f0d9b5"
DARK_COLOR = "#b58863"
HIGHLIGHT_COLOR = "#f6f669"  # light yellow, stands out on both light/dark squares
logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")

# Global engine + lock
engine = None
root = None
engine_lock = threading.Lock()
chess_trainer = None


def start_engine():
    """Starts Stockfish engine safely."""
    global engine
    try:
        if engine:
            try:
                engine.quit()
            except Exception:
                pass
        engine = chess.engine.SimpleEngine.popen_uci(STOCKFISH_PATH)
        logging.info("Stockfish started successfully.")
    except Exception as e:
        logging.error(f"Failed to start Stockfish: {e}")
        engine = None


start_engine()


@atexit.register
def cleanup():
    if engine:
        try:
            engine.quit()
        except Exception:
            pass


def validate_fen(fen):
    """Strict FEN validation to prevent illegal positions."""
    try:
        board = chess.Board(fen)
        if board.is_valid():
            return True
        return False
    except Exception:
        return False


def find_mate_sequence(fen, retry=True, depth=10):
    """Return a list of UCI moves that leads to mate from the given FEN.

    This uses engine.play in a loop. If no mate is found within the search (or engine
    cannot find a mate), a ValueError is raised.
    """
    global engine
    if not validate_fen(fen):
        raise ValueError("Invalid or illegal FEN.")

    with engine_lock:
        if not engine:
            start_engine()
            if not engine:
                raise RuntimeError("Stockfish could not be started.")

        # Reset search state by reloading position
        board = chess.Board(fen)
        mate_moves = []

        try:
            while not board.is_game_over():
                result = engine.play(board, chess.engine.Limit(depth=depth))
                if result.move is None:
                    break
                mate_moves.append(result.move.uci())
                board.push(result.move)

                if board.is_checkmate():
                    break
        except (chess.engine.EngineTerminatedError, chess.engine.EngineError) as e:
            logging.error(f"Engine crashed during analysis: {e}")
            start_engine()
            if retry:
                logging.info("Retrying mate sequence after Stockfish restart...")
                return find_mate_sequence(fen, retry=False, depth=depth)
            raise RuntimeError("Stockfish crashed and retry failed.")
        except Exception:
            logging.error(f"Unexpected error in analysis: {traceback.format_exc()}")
            raise

    if not board.is_checkmate():
        raise ValueError("No mate sequence found.")

    return mate_moves


# Shared puzzle list
fen_list = [
    "r1bq2r1/b4pk1/p1pp1p2/1p2pP2/1P2P1PB/3P4/1PPQ2P1/R3K2R w - - 0 1",
    "1n5r/B1p5/N1PpQ1b1/1pPP4/5n1p/1P1k1B1P/1PR2pPK/Nr2bq2 w - - 0 1"
]


class ChessTrainer:
    def __init__(self, root, fen_list):
        self.root = root
        self.fen_list = fen_list
        self.fen_index = 0
        self.start_fen = None
        self.sequence = []
        self.current_index = 0
        self.selected_square = None
        self.status_var = tk.StringVar()
        self.our_color = None
        self.opponent_color = None

        self.board_frame = tk.Frame(root)
        self.board_frame.pack()

        self.controls = tk.Frame(root)
        self.controls.pack()
        tk.Button(self.controls, text="Prev", command=self.prev_puzzle).pack(side="left")
        tk.Button(self.controls, text="Next", command=self.next_puzzle).pack(side="left")
        tk.Button(self.controls, text="Reload Puzzles", command=self.reload_puzzles).pack(side="left")

        self.status_label = tk.Label(root, textvariable=self.status_var)
        self.status_label.pack()

        self.canvas = tk.Canvas(self.board_frame, width=8*SQUARE_SIZE, height=8*SQUARE_SIZE)
        self.canvas.pack()
        self.canvas.bind("<Button-1>", self.on_click)

        self.images = {}
        self.load_images()

        nav_frame = tk.Frame(self.board_frame)
        nav_frame.pack()
        tk.Button(nav_frame, text="⏮ Back", command=self.step_back).pack(side=tk.LEFT)
        tk.Button(nav_frame, text="▶ Forward", command=self.step_forward).pack(side=tk.LEFT)
        tk.Button(nav_frame, text="Auto Play", command=self.auto_play).pack(side=tk.LEFT)
        root.bind("<Right>", lambda e: self.step_forward())
        root.bind("<Left>", lambda e: self.step_back())
        

        self.load_puzzle()

    def load_images(self):
        pieces = ["bp", "br", "bn", "bb", "bq", "bk",
                  "wp", "wr", "wn", "wb", "wq", "wk"]
        try:
            resample_mode = Image.Resampling.LANCZOS
        except AttributeError:
            resample_mode = Image.ANTIALIAS

        for p in pieces:
            img_path = os.path.join(PIECES_FOLDER, f"{p}.png")
            try:
                img = Image.open(img_path).resize((SQUARE_SIZE, SQUARE_SIZE), resample_mode)
                self.images[p] = ImageTk.PhotoImage(img)
            except FileNotFoundError:
                logging.warning(f"Missing piece image: {img_path}")
            except Exception as e:
                logging.error(f"Error loading image {img_path}: {e}")

    def load_puzzle(self):
        try:
            self.start_fen = self.fen_list[self.fen_index]
            start_board = chess.Board(self.start_fen)

            # Store our and opponent's colors
            self.our_color = start_board.turn
            self.opponent_color = not start_board.turn

            # Reset state
            self.selected_square = None
            self.current_index = 0

            self.sequence = find_mate_sequence(self.start_fen)
            
            self.status_var.set(f"Puzzle {self.fen_index+1} of {len(self.fen_list)} — Mate in {len(self.sequence)//2 - 1}")
            self.show_position(self.current_index)
        except ValueError as e:
            self.canvas.delete("all")
            self.canvas.create_text(150, 150, text="No mate found", font=("Arial", 16))
            logging.warning(f"No mate found for puzzle {self.start_fen}")
        except RuntimeError as e:
            messagebox.showerror("Engine Error", str(e))
        except Exception as e:
            logging.error(f"Error loading puzzle: {traceback.format_exc()}")
            messagebox.showerror("Error", f"Failed to load puzzle: {e}")

    def get_perspective_move(self, move):
        # move is like 'd2d4'
        from_rank = str(9 - int(move[1]))
        to_rank = str(9 - int(move[3]))
        return f"{move[0]}{from_rank}{move[2]}{to_rank}"

    def show_position(self, move_index):
        board = chess.Board(self.start_fen)
        last_move = None
        for move in self.sequence[:move_index]:
            board.push_uci(move)
            last_move = move  # keep track of last move played

        self.canvas.delete("all")

        # Determine from/to squares for highlight
        highlight_squares = []
        if last_move:
            try:
                modified_last_move = self.get_perspective_move(last_move)
                move_obj = chess.Move.from_uci(modified_last_move)
                highlight_squares = [move_obj.from_square, move_obj.to_square]
            except Exception:
                # If perspective conversion fails, just skip highlight
                highlight_squares = []

        for rank in range(8):
            for file in range(8):
                square_index = chess.square(file, rank)
                x1 = file * SQUARE_SIZE
                y1 = rank * SQUARE_SIZE
                color = LIGHT_COLOR if (file + rank) % 2 == 0 else DARK_COLOR
                # If this square is in highlight_squares, override with highlight color
                if square_index in highlight_squares:
                    color = HIGHLIGHT_COLOR
                self.canvas.create_rectangle(x1, y1, x1+SQUARE_SIZE, y1+SQUARE_SIZE, fill=color, outline=color)


        for square in chess.SQUARES:
            piece = board.piece_at(square)
            if piece:
                col = chess.square_file(square)
                row = 7 - chess.square_rank(square)
                x = col * SQUARE_SIZE
                y = row * SQUARE_SIZE
                img_key = ("w" if piece.color == chess.WHITE else "b") + piece.symbol().lower()
                if img_key in self.images:
                    self.canvas.create_image(x, y, anchor="nw", image=self.images[img_key])

    def step_forward(self):
        if self.current_index < len(self.sequence):
            self.current_index += 1
            self.show_position(self.current_index)

    def step_back(self):
        if self.current_index > 0:
            self.current_index -= 1
            self.show_position(self.current_index)

    def auto_play(self):
        if self.current_index < len(self.sequence):
            self.step_forward()
            self.root.after(800, self.auto_play)

    def on_click(self, event):
        file = event.x // SQUARE_SIZE
        rank = 7 - (event.y // SQUARE_SIZE)
        square = chess.square(file, rank)

        if self.selected_square is None:
            self.selected_square = square
            return

        # Build board up to current position
        board = chess.Board(self.start_fen)
        for move in self.sequence[:self.current_index]:
            board.push_uci(move)

        # If we've already played all moves, ignore further clicks
        if self.current_index >= len(self.sequence):
            self.status_var.set("Puzzle already completed.")
            self.selected_square = None
            return

        move = chess.Move(self.selected_square, square)

        # Handle promotions: try queen promotion if the plain move isn't legal
        if move not in board.legal_moves:
            try:
                piece = board.piece_at(self.selected_square)
                if piece and piece.piece_type == chess.PAWN and chess.square_rank(square) in (0, 7):
                    promo_move = chess.Move(self.selected_square, square, promotion=chess.QUEEN)
                    if promo_move in board.legal_moves:
                        move = promo_move
            except Exception:
                pass

        if move in board.legal_moves:
            # Guard index access (fixed the IndexError by checking bounds)
            if self.current_index < len(self.sequence):
                correct_uci = self.sequence[self.current_index]
            else:
                correct_uci = None

            try:
                if correct_uci and move.uci() == correct_uci:
                    # Exact expected move
                    self.step_forward()
                else:
                    # Try to find if mate is still possible in same number of moves
                    board.push(move)
                    try:
                        fen_only = board.fen()
                        new_mate_moves = find_mate_sequence(fen_only)

                        remaining_before = len(self.sequence) - self.current_index
                        # After the user's move, the engine should be able to mate in remaining_before - 1 plies
                        if len(new_mate_moves) == (remaining_before - 1):
                            # Accept alternative correct path: replace the remainder of the sequence
                            self.sequence = self.sequence[:self.current_index] + [move.uci()] + new_mate_moves
                            self.step_forward()
                        else:
                            self.status_var.set("Wrong move! This increases mate length.")
                    except Exception as e:
                        logging.debug(f"Alternative mate check failed: {e}")
                        self.status_var.set("Wrong move! Try again.")
            except Exception as e:
                logging.error(f"Error handling click move comparison: {e}")
                self.status_var.set("Error processing move.")
        else:
            self.status_var.set("Illegal move.")

        self.selected_square = None

    def prev_puzzle(self):
        if self.fen_index > 0:
            self.fen_index -= 1
            self.load_puzzle()

    def next_puzzle(self):
        if self.fen_index < len(self.fen_list) - 1:
            self.fen_index += 1
            self.load_puzzle()

    def reload_puzzles(self):
        self.fen_index = len(self.fen_list) - 1
        self.status_var.set(f"Puzzle {self.fen_index + 1} of {len(self.fen_list)}")
        self.load_puzzle()
    


# === FASTAPI SERVER ===
app = FastAPI()


@app.post("/add_puzzle")
async def add_puzzle(req: Request):
    global chess_trainer
    try:
        data = await req.json()
        fen = data.get("fen")
        if not fen:
            return {"status": "error", "reason": "Missing 'fen' field"}
        if not validate_fen(fen):
            return {"status": "error", "reason": "Invalid FEN"}
        if fen in fen_list:
            return {"status": "error", "reason": "FEN already exists"}
        fen_list.append(fen)
        print(fen)
        ui_queue.put_nowait({"type": "new_puzzle", "index": len(fen_list)-1})
        return {"status": "success", "total": len(fen_list)}
    except Exception as e:
        logging.error(f"Error in /add_puzzle: {traceback.format_exc()}")
        return {"status": "error", "reason": str(e)}


def periodic_refresh():
    try:
        while True:
            msg = ui_queue.get_nowait()
            if isinstance(msg, dict) and msg.get("type") == "new_puzzle":
                idx = int(msg["index"])
                chess_trainer.fen_index = idx
                chess_trainer.load_puzzle()
    except queue.Empty:
        pass
    except Exception as e:
        logging.error(f"[WARN] periodic_refresh queue handling error: {e}")

    root.after(300, periodic_refresh)


def start_api():
    uvicorn.run(app, host="0.0.0.0", port=9756)


if __name__ == "__main__":
    threading.Thread(target=start_api, daemon=True).start()
    root = tk.Tk()
    chess_trainer = ChessTrainer(root, fen_list)
    periodic_refresh()
    root.mainloop()
