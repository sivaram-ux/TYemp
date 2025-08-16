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

# --- Setup ---
# Configure logging to see server and engine status.
logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")

# Create a thread-safe queue for communication between the API and the GUI.
ui_queue = queue.Queue()

# Global state dictionary and a lock to make it thread-safe.
# The GUI will write to this, and the API will read from it.
game_state = {}
game_state_lock = threading.Lock()

# Global variables for the application instance and the engine.
app_instance = None
engine = None


# ===== SETTINGS =====
# IMPORTANT: Update this path to your Stockfish executable.
STOCKFISH_PATH = "/Users/sivaram/Desktop/stockfish-modified/Stockfish/src/stockfish"
PIECES_FOLDER = "chess.com pieces"
SQUARE_SIZE = 64
LIGHT_COLOR = "#f0d9b5"
DARK_COLOR = "#b58863"
HIGHLIGHT_COLOR = "#f7ec6e"
MOVE_HIGHLIGHT_COLOR = "#aad751"
AVAILABLE_MOVE_COLOR = "#77dd77"
MAX_MOVES_PER_PLAYER = 6

PIECE_VALUES = {
    chess.PAWN: 1, chess.KNIGHT: 3, chess.BISHOP: 3,
    chess.ROOK: 5, chess.QUEEN: 9
}

# --- Engine Management ---

def start_engine():
    """Starts the Stockfish engine and handles potential errors."""
    global engine
    if not os.path.exists(STOCKFISH_PATH):
        logging.error(f"Stockfish not found at: {STOCKFISH_PATH}")
        messagebox.showerror("Engine Error", f"Stockfish executable not found at the specified path. Please update STOCKFISH_PATH in the script.")
        engine = None
        return

    try:
        if engine:
            try:
                engine.quit()
            except Exception:
                pass
        engine = chess.engine.SimpleEngine.popen_uci(STOCKFISH_PATH)
        logging.info("Stockfish engine started successfully.")
    except Exception as e:
        logging.error(f"Failed to start Stockfish: {e}")
        messagebox.showerror("Engine Error", f"Could not start Stockfish. Ensure the path is correct and the file is executable.\n\nError: {e}")
        engine = None

@atexit.register
def cleanup_engine():
    """Ensures the engine is properly shut down when the script exits."""
    if engine:
        try:
            logging.info("Quitting Stockfish engine.")
            engine.quit()
        except Exception:
            pass

# --- Helper Functions ---

def sanitize_fen(raw_fen):
    """Validates and cleans a FEN string, returning a valid FEN or the default."""
    if not raw_fen or not isinstance(raw_fen, str):
        return chess.STARTING_FEN
    
    raw_fen = raw_fen.strip()
    try:
        # Direct validation
        board = chess.Board(raw_fen)
        if board.is_valid():
            return raw_fen
    except ValueError:
        # Try to fix by taking the main 6 parts
        tokens = raw_fen.split()
        if len(tokens) >= 6:
            candidate = " ".join(tokens[:6])
            try:
                board = chess.Board(candidate)
                if board.is_valid():
                    return candidate
            except ValueError:
                pass # Fallback to default
    
    logging.warning(f"Invalid FEN '{raw_fen}' provided. Falling back to starting position.")
    return chess.STARTING_FEN


def mirror_board(board: chess.Board) -> chess.Board:
    """
    Returns a new board with pieces mirrored vertically.
    This is a non-standard chess operation that flips the pawn directions.
    Note: Castling rights and en-passant squares are reset for simplicity.
    """
    new_board = chess.Board.empty()
    for sq in chess.SQUARES:
        piece = board.piece_at(sq)
        if piece:
            file = chess.square_file(sq)
            rank = chess.square_rank(sq)
            mirrored_rank = 7 - rank
            mirrored_sq = chess.square(file, mirrored_rank)
            new_board.set_piece_at(mirrored_sq, piece)

    # The side to move should also be flipped.
    new_board.turn = not board.turn
    new_board.castling_rights = 0
    new_board.ep_square = None
    return new_board


# --- Main Application Class ---

class ChessBeastAutomated:
    def __init__(self, root):
        self.root = root
        self.root.title("Chess Beast Mode (Automated)")

        # --- Game State ---
        self.board = chess.Board()
        self.user_is_white = True
        self.flip_view = False # True if user is black
        self.white_moves = 0
        self.black_moves = 0
        self.selected_square = None
        self.legal_targets = []
        self.last_move = None
        self.move_stack = []
        self.history_index = -1 # -1 means at the start, before any moves
        self.initial_fen = self.board.fen()

        # --- GUI Elements ---
        self.setup_gui()
        
        # --- Load Assets ---
        self.piece_images = self.load_piece_images()
        
        # --- Initial Draw ---
        self.draw_board()
        self.update_all_info()

        # Set up cleanup on window close
        self.root.protocol("WM_DELETE_WINDOW", self.quit)

    def setup_gui(self):
        """Creates and packs all the Tkinter widgets."""
        top_frame = tk.Frame(self.root)
        top_frame.pack(side=tk.TOP, fill=tk.X, padx=5, pady=5)

        tk.Button(top_frame, text="Flip Pawns", command=self.api_flip_pawns).pack(side=tk.LEFT)
        tk.Button(top_frame, text="Quit", command=self.quit).pack(side=tk.RIGHT)

        self.canvas = tk.Canvas(self.root, width=8 * SQUARE_SIZE, height=8 * SQUARE_SIZE)
        self.canvas.pack()
        self.canvas.bind("<Button-1>", self.on_click)

        bottom_frame = tk.Frame(self.root)
        bottom_frame.pack(side=tk.BOTTOM, fill=tk.X, padx=5, pady=5)

        self.whose_label = tk.Label(bottom_frame, text="", font=("Helvetica", 12, "bold"))
        self.whose_label.pack(pady=2)

        info_line = tk.Frame(bottom_frame)
        info_line.pack(fill=tk.X)
        self.eval_label = tk.Label(info_line, text="Eval: ...", width=20)
        self.eval_label.pack(side=tk.LEFT, padx=4)
        self.mat_label = tk.Label(info_line, text="Material - W:0 B:0", width=30)
        self.mat_label.pack(side=tk.LEFT, padx=4)

        dots_frame = tk.Frame(bottom_frame)
        dots_frame.pack(pady=6)
        self.white_dots_label = tk.Label(dots_frame, text="", font=("Courier", 14))
        self.white_dots_label.pack(side=tk.LEFT, padx=8)
        self.black_dots_label = tk.Label(dots_frame, text="", font=("Courier", 14))
        self.black_dots_label.pack(side=tk.LEFT, padx=8)
        
        # --- Navigation Buttons ---
        nav_frame = tk.Frame(bottom_frame)
        nav_frame.pack(pady=4)
        self.back_button = tk.Button(nav_frame, text="Back", command=self.go_back)
        self.back_button.pack(side=tk.LEFT, padx=5)
        self.forward_button = tk.Button(nav_frame, text="Forward", command=self.go_forward)
        self.forward_button.pack(side=tk.LEFT, padx=5)


    def load_piece_images(self):
        """Loads piece images from the specified folder."""
        pieces = {}
        if not os.path.isdir(PIECES_FOLDER):
            logging.warning(f"Pieces folder not found: {PIECES_FOLDER}. Pieces will not be displayed.")
            return pieces
            
        resample_mode = Image.Resampling.LANCZOS if hasattr(Image, 'Resampling') else Image.ANTIALIAS
        for color in ['w', 'b']:
            for piece in ['p', 'n', 'b', 'r', 'q', 'k']:
                filename = f"{color}{piece}.png"
                full_path = os.path.join(PIECES_FOLDER, filename)
                try:
                    image = Image.open(full_path).resize((SQUARE_SIZE, SQUARE_SIZE), resample_mode)
                    pieces[f"{color}{piece}"] = ImageTk.PhotoImage(image)
                except FileNotFoundError:
                    logging.warning(f"Missing piece image: {full_path}")
                except Exception as e:
                    logging.error(f"Error loading image {full_path}: {e}")
        return pieces

    def draw_board(self):
        """Redraws the entire chessboard on the canvas."""
        self.canvas.delete("all")
        for rank in range(8):
            for file in range(8):
                # Adjust for flipped view
                draw_rank = rank if not self.flip_view else 7 - rank
                draw_file = file if not self.flip_view else 7 - file
                square = chess.square(draw_file, 7 - draw_rank)

                # Determine square color
                color = LIGHT_COLOR if (rank + file) % 2 == 0 else DARK_COLOR
                if self.selected_square == square:
                    color = HIGHLIGHT_COLOR
                elif self.last_move and square in (self.last_move.from_square, self.last_move.to_square):
                    color = MOVE_HIGHLIGHT_COLOR
                elif square in self.legal_targets:
                    color = AVAILABLE_MOVE_COLOR
                
                self.canvas.create_rectangle(
                    file * SQUARE_SIZE, rank * SQUARE_SIZE,
                    (file + 1) * SQUARE_SIZE, (rank + 1) * SQUARE_SIZE,
                    fill=color, outline=""
                )

                # Draw piece
                piece = self.board.piece_at(square)
                if piece:
                    tag = ('w' if piece.color == chess.WHITE else 'b') + piece.symbol().lower()
                    img = self.piece_images.get(tag)
                    if img:
                        self.canvas.create_image(
                            (file + 0.5) * SQUARE_SIZE, (rank + 0.5) * SQUARE_SIZE, image=img
                        )

    def on_click(self, event):
        """Handles user clicks on the chessboard."""
        # Clicking is disabled when not at the head of the move history
        if self.history_index != len(self.move_stack) - 1:
            messagebox.showinfo("History Mode", "Cannot make moves while browsing history. Use 'Forward' to go to the latest move.")
            return

        if self.board.is_game_over():
            return
        
        is_user_turn = (self.board.turn == chess.WHITE and self.user_is_white) or \
                       (self.board.turn == chess.BLACK and not self.user_is_white)
        if not is_user_turn:
            return

        moves_left = (self.white_moves if self.user_is_white else self.black_moves) < MAX_MOVES_PER_PLAYER
        if not moves_left:
            messagebox.showinfo("Move Limit", "You have used all your moves.")
            return

        file = event.x // SQUARE_SIZE
        rank = event.y // SQUARE_SIZE
        real_file = file if not self.flip_view else 7 - file
        real_rank = 7 - rank if not self.flip_view else rank
        square = chess.square(real_file, real_rank)

        if self.selected_square is None:
            piece = self.board.piece_at(square)
            if piece and piece.color == self.board.turn:
                self.selected_square = square
                self.legal_targets = [m.to_square for m in self.board.legal_moves if m.from_square == square]
                self.draw_board()
        else:
            move = chess.Move(self.selected_square, square)
            if self.board.piece_at(self.selected_square).piece_type == chess.PAWN:
                if chess.square_rank(square) in (0, 7):
                    move.promotion = chess.QUEEN

            if move in self.board.legal_moves:
                self.execute_move(move)
                self.root.after(100, self.maybe_engine_move)
            
            self.selected_square = None
            self.legal_targets = []
            self.draw_board()

    def execute_move(self, move: chess.Move):
        """Pushes a move to the board and updates state. Handles history truncation."""
        if self.board.is_game_over():
            return
        
        # If we are in the past, truncate the future history before adding a new move.
        if self.history_index < len(self.move_stack) - 1:
            self.move_stack = self.move_stack[:self.history_index + 1]

        self.board.push(move)
        self.last_move = move
        self.move_stack.append(move)
        self.history_index += 1
        
        # This function will recalculate move counts from the stack
        self.recalculate_state_from_history()
        self.draw_board()

    def maybe_engine_move(self):
        """Checks if it's the engine's turn and if it has moves left, then plays."""
        if self.history_index != len(self.move_stack) - 1:
            return # Don't make engine moves when in history mode

        if self.board.is_game_over():
            self.update_all_info()
            return
        
        is_engine_turn = (self.board.turn == chess.BLACK and self.user_is_white) or \
                         (self.board.turn == chess.WHITE and not self.user_is_white)
        
        if is_engine_turn:
            engine_moves_left = (self.black_moves if self.user_is_white else self.white_moves) < MAX_MOVES_PER_PLAYER
            if engine_moves_left:
                self.play_engine_move()
            else:
                logging.info("Engine has no moves left.")
                self.update_all_info()

    def play_engine_move(self):
        """Calculates and plays the best move for the engine in a separate thread."""
        if not engine:
            logging.error("Engine not running, cannot make a move.")
            return

        def move_thread():
            try:
                limit = chess.engine.Limit(depth=10)
                result = engine.play(self.board, limit)
                if result.move:
                    self.root.after(0, self.execute_move, result.move)
            except Exception as e:
                logging.error(f"Engine move calculation failed: {e}")

        threading.Thread(target=move_thread, daemon=True).start()

    def update_all_info(self):
        """Updates all labels and the shared game state for the API."""
        # Update Nav button states
        self.back_button.config(state=tk.NORMAL if self.history_index >= 0 else tk.DISABLED)
        self.forward_button.config(state=tk.NORMAL if self.history_index < len(self.move_stack) - 1 else tk.DISABLED)

        who = "White to move" if self.board.turn == chess.WHITE else "Black to move"
        player_side = "You: White" if self.user_is_white else "You: Black"
        self.whose_label.config(text=f"{who} | {player_side}")

        white_mat, black_mat = 0, 0
        for sq in chess.SQUARES:
            p = self.board.piece_at(sq)
            if p:
                val = PIECE_VALUES.get(p.piece_type, 0)
                if p.color == chess.WHITE: white_mat += val
                else: black_mat += val
        self.mat_label.config(text=f"Material - W:{white_mat} B:{black_mat}")

        white_dots = "White: " + "".join("●" if i < self.white_moves else "○" for i in range(MAX_MOVES_PER_PLAYER))
        black_dots = "Black: " + "".join("●" if i < self.black_moves else "○" for i in range(MAX_MOVES_PER_PLAYER))
        self.white_dots_label.config(text=white_dots)
        self.black_dots_label.config(text=black_dots)

        with game_state_lock:
            game_state['fen'] = self.board.fen()
            game_state['turn'] = 'white' if self.board.turn == chess.WHITE else 'black'
            game_state['moves_left_white'] = MAX_MOVES_PER_PLAYER - self.white_moves
            game_state['moves_left_black'] = MAX_MOVES_PER_PLAYER - self.black_moves
            game_state['history'] = [m.uci() for m in self.move_stack]
            game_state['is_game_over'] = self.board.is_game_over()
            game_state['result'] = self.board.result() if self.board.is_game_over() else "*"

        def eval_thread():
            eval_display = "Eval: N/A"
            if engine and not self.board.is_game_over():
                try:
                    info = engine.analyse(self.board, chess.engine.Limit(depth=10))
                    score = info["score"].white()
                    if score.is_mate():
                        eval_display = f"Eval: Mate in {score.mate()}"
                    else:
                        eval_display = f"Eval: {score.score() / 100.0:.2f}"
                except Exception:
                    eval_display = "Eval: Error"
            
            self.root.after(0, lambda: self.eval_label.config(text=eval_display))
            with game_state_lock:
                game_state['evaluation'] = eval_display

        threading.Thread(target=eval_thread, daemon=True).start()

    def recalculate_state_from_history(self):
        """
        Resets board to initial FEN and replays moves up to history_index.
        This is the most reliable way to update board state and move counts.
        """
        temp_board = chess.Board(self.initial_fen)
        # Determine who started based on the initial FEN
        starting_player_is_white = temp_board.turn == chess.WHITE
        
        w_moves = 0
        b_moves = 0

        for i in range(self.history_index + 1):
            move = self.move_stack[i]
            # Determine who made the move
            if temp_board.turn == chess.WHITE:
                w_moves += 1
            else:
                b_moves += 1
            temp_board.push(move)
        
        self.board = temp_board
        self.white_moves = w_moves
        self.black_moves = b_moves
        self.last_move = self.move_stack[self.history_index] if self.history_index >= 0 else None
        
        self.update_all_info()

    def go_back(self):
        """Steps back one move in the history."""
        if self.history_index >= 0:
            self.history_index -= 1
            self.recalculate_state_from_history()
            self.draw_board()

    def go_forward(self):
        """Steps forward one move in the history."""
        if self.history_index < len(self.move_stack) - 1:
            self.history_index += 1
            self.recalculate_state_from_history()
            self.draw_board()

    # --- API Command Handlers ---
    def api_new_game(self, fen, play_as):
        """Resets the game to a new state based on API command."""
        logging.info(f"API: Starting new game. FEN: {fen}, Play as: {play_as}")
        self.initial_fen = sanitize_fen(fen)
        self.board = chess.Board(self.initial_fen)
        self.user_is_white = (play_as.lower() == 'w')
        self.flip_view = not self.user_is_white
        
        self.white_moves = 0
        self.black_moves = 0
        self.move_stack = []
        self.history_index = -1
        self.last_move = None
        self.selected_square = None
        self.legal_targets = []

        self.update_all_info()
        self.draw_board()
        
        self.root.after(100, self.maybe_engine_move)

    def api_make_move(self, uci_move):
        """Executes a move received from the API."""
        logging.info(f"API: Received move {uci_move}")
        try:
            move = chess.Move.from_uci(uci_move)
            if move in self.board.legal_moves:
                self.execute_move(move)
                self.root.after(100, self.maybe_engine_move)
            else:
                logging.warning(f"API: Illegal move '{uci_move}' received.")
        except Exception as e:
            logging.error(f"API: Invalid move format '{uci_move}': {e}")

    def api_flip_pawns(self):
        """Mirrors the board state."""
        logging.info("API: Flipping pawns.")
        self.board = mirror_board(self.board)
        self.flip_view = not self.flip_view # Keep player orientation
        self.update_all_info()
        self.draw_board()

    def quit(self):
        """Shuts down the application."""
        cleanup_engine()
        self.root.destroy()

# === FASTAPI SERVER ===
app = FastAPI()

@app.post("/new_game")
async def add_puzzle(req: Request):
    """API endpoint to start a new game."""
    try:
        data = await req.json()
        fen = data.get("fen", chess.STARTING_FEN)
        play_as = data.get("play_as", "w")
        if play_as not in ['w', 'b']:
            return {"status": "error", "reason": "play_as must be 'w' or 'b'"}

        ui_queue.put({"type": "new_game", "fen": fen, "play_as": play_as})
        return {"status": "success", "message": "New game command issued."}
    except Exception as e:
        logging.error(f"API Error in /new_game: {traceback.format_exc()}")
        return {"status": "error", "reason": str(e)}

# @app.post("/make_move")
# async def make_move(req: Request):
#     """API endpoint to make a move."""
#     try:
#         data = await req.json()
#         move = data.get("move")
#         if not move:
#             return {"status": "error", "reason": "Missing 'move' field (e.g., 'e2e4')"}
        
#         ui_queue.put({"type": "make_move", "move": move})
#         return {"status": "success", "message": f"Move '{move}' command issued."}
#     except Exception as e:
#         logging.error(f"API Error in /make_move: {traceback.format_exc()}")
#         return {"status": "error", "reason": str(e)}

# @app.post("/flip")
# async def flip_board_api(req: Request):
#     """API endpoint to flip the pawns."""
#     ui_queue.put({"type": "flip"})
#     return {"status": "success", "message": "Flip command issued."}

@app.get("/game_state")
async def get_game_state():
    """API endpoint to get the current game state."""
    with game_state_lock:
        return copy.deepcopy(game_state)

# --- GUI and Server Integration ---

def periodic_ui_refresh():
    """
    Checks the queue for commands from the API server and executes them.
    This runs on the main GUI thread.
    """
    global app_instance
    try:
        while not ui_queue.empty():
            msg = ui_queue.get_nowait()
            if not app_instance:
                continue

            msg_type = msg.get("type")
            if msg_type == "new_game":
                app_instance.api_new_game(msg["fen"], msg["play_as"])
            #elif msg_type == "make_move":
                #app_instance.api_make_move(msg["move"])
            #elif msg_type == "flip":
                #app_instance.api_flip_pawns()

    except queue.Empty:
        pass
    except Exception as e:
        logging.error(f"Error in UI refresh loop: {e}")
    
    root.after(300, periodic_ui_refresh)

def start_api_server():
    """Runs the FastAPI server in a separate thread."""
    uvicorn.run(app, host="0.0.0.0", port=5677)


if __name__ == "__main__":
    api_thread = threading.Thread(target=start_api_server, daemon=True)
    api_thread.start()
    
    start_engine()

    root = tk.Tk()
    app_instance = ChessBeastAutomated(root)
    
    periodic_ui_refresh()
    
    root.mainloop()

