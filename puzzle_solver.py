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
    """Strict FEN validation to prevent illegal positions with detailed error reporting."""
    try:
        board = chess.Board(fen)
        if board.is_valid():
            return True
        else:
            # Log the specific validation errors
            status = board.status()
            error_messages = []
            
            if status & chess.STATUS_NO_WHITE_KING:
                error_messages.append("No white king")
            if status & chess.STATUS_NO_BLACK_KING:
                error_messages.append("No black king")
            if status & chess.STATUS_TOO_MANY_KINGS:
                error_messages.append("Too many kings")
            if status & chess.STATUS_TOO_MANY_WHITE_PAWNS:
                error_messages.append("Too many white pawns")
            if status & chess.STATUS_TOO_MANY_BLACK_PAWNS:
                error_messages.append("Too many black pawns")
            if status & chess.STATUS_PAWNS_ON_BACKRANK:
                error_messages.append("Pawns on back rank")
            if status & chess.STATUS_TOO_MANY_WHITE_PIECES:
                error_messages.append("Too many white pieces")
            if status & chess.STATUS_TOO_MANY_BLACK_PIECES:
                error_messages.append("Too many black pieces")
            if status & chess.STATUS_BAD_CASTLING_RIGHTS:
                error_messages.append("Bad castling rights")
            if status & chess.STATUS_INVALID_EP_SQUARE:
                error_messages.append("Invalid en passant square")
            if status & chess.STATUS_OPPOSITE_CHECK:
                error_messages.append("Opposite side in check")
            if status & chess.STATUS_EMPTY:
                error_messages.append("Empty board")
                
            logging.warning(f"FEN validation failed: {', '.join(error_messages) if error_messages else 'Unknown error'}")
            return False
    except Exception as e:
        logging.error(f"FEN parsing exception: {e}")
        return False


def find_best_mate_sequence(fen, retry=True, max_depth=20):
    """Find the shortest mate sequence where the side to move delivers checkmate.
    
    Returns a tuple: (mate_moves_list, mate_in_n) where mate_in_n is the number 
    of moves for the side to move to deliver mate.
    """
    global engine
    if not validate_fen(fen):
        raise ValueError("Invalid or illegal FEN.")

    with engine_lock:
        if not engine:
            start_engine()
            if not engine:
                raise RuntimeError("Stockfish could not be started.")

        board = chess.Board(fen)
        side_to_move = board.turn
        
        try:
            # First, check if there's a mate available using score evaluation
            info = engine.analyse(board, chess.engine.Limit(depth=max_depth))
            score = info["score"]
            
            # Convert PovScore to relative score from white's perspective
            relative_score = score.white()
            
            # Check if we have a forced mate
            if relative_score.is_mate():
                mate_in = relative_score.mate()
                
                # If mate_in is positive, white has mate
                # If mate_in is negative, black has mate
                # We need to check if the side to move has mate
                if (mate_in > 0 and side_to_move == chess.WHITE) or (mate_in < 0 and side_to_move == chess.BLACK):
                    # Side to move has mate
                    actual_mate_in = abs(mate_in)
                    side_name = "White" if side_to_move else "Black"
                    logging.info(f"Found mate in {actual_mate_in} for {side_name}")
                    
                    # Now get the actual sequence
                    mate_moves = []
                    temp_board = board.copy()
                    
                    # Play the best moves to reach mate
                    moves_played = 0
                    while not temp_board.is_game_over() and moves_played < actual_mate_in * 2:
                        result = engine.play(temp_board, chess.engine.Limit(depth=max_depth))
                        if result.move is None:
                            break
                        mate_moves.append(result.move.uci())
                        temp_board.push(result.move)
                        moves_played += 1
                        
                        if temp_board.is_checkmate():
                            break
                    
                    # Verify that the final position is checkmate and the right side won
                    if temp_board.is_checkmate():
                        winner = not temp_board.turn  # The side that just moved won
                        if winner == side_to_move:
                            return mate_moves, actual_mate_in
                        else:
                            logging.warning(f"Mate sequence doesn't end with side to move winning")
                    
                else:
                    # Opponent has mate, not the side to move
                    opponent_mate_in = abs(mate_in)
                    opponent_name = "Black" if side_to_move else "White"
                    logging.warning(f"Position has mate in {opponent_mate_in} for {opponent_name}, not side to move")
                    raise ValueError(f"No mate available for the side to move. {opponent_name} has mate in {opponent_mate_in}.")
            
            else:
                # No forced mate found
                logging.warning("No forced mate found in position")
                raise ValueError("No mate sequence found for the side to move.")
                
        except (chess.engine.EngineTerminatedError, chess.engine.EngineError) as e:
            logging.error(f"Engine crashed during analysis: {e}")
            start_engine()
            if retry:
                logging.info("Retrying mate sequence after Stockfish restart...")
                return find_best_mate_sequence(fen, retry=False, max_depth=max_depth)
            raise RuntimeError("Stockfish crashed and retry failed.")
        except Exception as e:
            logging.error(f"Unexpected error in analysis: {traceback.format_exc()}")
            raise

    raise ValueError("No mate sequence found for the side to move.")


def find_mate_sequence(fen, retry=True, depth=20):
    """Wrapper function to maintain compatibility with existing code."""
    try:
        moves, mate_in = find_best_mate_sequence(fen, retry, depth)
        return moves
    except Exception as e:
        logging.error(f"Error in find_mate_sequence: {e}")
        raise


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
        self.mate_in_moves = 0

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

            # Get the best mate sequence and mate-in number
            self.sequence, self.mate_in_moves = find_best_mate_sequence(self.start_fen)
            
            # Determine whose turn it is
            turn_text = "White" if self.our_color else "Black"
            self.status_var.set(f"Puzzle {self.fen_index+1} of {len(self.fen_list)} — {turn_text} to play and mate in {self.mate_in_moves}")
            self.show_position(self.current_index)
            
        except ValueError as e:
            self.canvas.delete("all")
            error_msg = str(e)
            self.canvas.create_text(4*SQUARE_SIZE, 4*SQUARE_SIZE, text=f"Error: {error_msg}", 
                                  font=("Arial", 12), width=6*SQUARE_SIZE, justify="center")
            logging.warning(f"Error with puzzle {self.start_fen}: {error_msg}")
            self.status_var.set(f"Puzzle {self.fen_index+1}: Error - {error_msg}")
            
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
                    
                    # Check if puzzle is completed
                    if self.current_index >= len(self.sequence):
                        # Verify final position is checkmate
                        final_board = chess.Board(self.start_fen)
                        for move_uci in self.sequence:
                            final_board.push_uci(move_uci)
                        if final_board.is_checkmate():
                            winner = "White" if self.our_color else "Black"
                            self.status_var.set(f"Puzzle completed! {winner} delivers mate in {self.mate_in_moves}!")
                        
                else:
                    # Try to find if mate is still possible in same number of moves
                    board.push(move)
                    try:
                        fen_only = board.fen()
                        new_mate_moves, new_mate_in = find_best_mate_sequence(fen_only)

                        # Check if this alternative move maintains the same mate-in number
                        remaining_moves_for_side = self.mate_in_moves
                        if new_mate_in <= remaining_moves_for_side:
                            # Accept alternative correct path: replace the remainder of the sequence
                            self.sequence = self.sequence[:self.current_index] + [move.uci()] + new_mate_moves
                            self.step_forward()
                            self.status_var.set(f"Alternative solution found! Mate in {new_mate_in}")
                        else:
                            self.status_var.set(f"Wrong move! This leads to mate in {new_mate_in}, not {self.mate_in_moves}.")
                    except Exception as e:
                        logging.debug(f"Alternative mate check failed: {e}")
                        self.status_var.set("Wrong move! This doesn't maintain the optimal mate sequence.")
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


@app.get("/status")
async def get_status():
    """Debug endpoint to check server status."""
    return {
        "status": "running",
        "total_puzzles": len(fen_list),
        "current_puzzle": chess_trainer.fen_index if chess_trainer else None,
        "queue_size": ui_queue.qsize(),
        "engine_status": "running" if engine else "stopped"
    }


@app.post("/add_puzzle")
async def add_puzzle(req: Request):
    global chess_trainer
    try:
        data = await req.json()
        fen = data.get("fen")
        force_add = data.get("force", False)  # Allow forcing invalid positions
        
        if not fen:
            logging.warning("API request missing 'fen' field")
            return {"status": "error", "reason": "Missing 'fen' field"}
            
        # Try basic FEN parsing first
        try:
            test_board = chess.Board(fen)
        except Exception as e:
            logging.warning(f"API request with unparseable FEN: {fen}, error: {e}")
            return {"status": "error", "reason": f"FEN parsing failed: {e}"}
            
        if not force_add and not validate_fen(fen):
            logging.warning(f"API request with invalid FEN: {fen}")
            # Try to provide more details about what's wrong
            try:
                board = chess.Board(fen)
                status = board.status()
                if status & chess.STATUS_TOO_MANY_BLACK_PIECES:
                    return {"status": "error", "reason": "Invalid FEN: Too many black pieces (use 'force': true to override)"}
                elif status & chess.STATUS_TOO_MANY_WHITE_PIECES:
                    return {"status": "error", "reason": "Invalid FEN: Too many white pieces (use 'force': true to override)"}
                else:
                    return {"status": "error", "reason": "Invalid FEN (use 'force': true to override)"}
            except:
                return {"status": "error", "reason": "Invalid FEN (use 'force': true to override)"}
                
        if fen in fen_list:
            logging.warning(f"API request with duplicate FEN: {fen}")
            return {"status": "error", "reason": "FEN already exists"}
            
        # Validate that the position has a mate for the side to move
        try:
            logging.info(f"Validating FEN for mate: {fen}")
            _, mate_in = find_best_mate_sequence(fen)
            fen_list.append(fen)
            new_index = len(fen_list) - 1
            logging.info(f"Added puzzle: {fen} (Mate in {mate_in}) at index {new_index}")
            
            # Put message in queue with error handling
            try:
                ui_queue.put_nowait({"type": "new_puzzle", "index": new_index})
                logging.info(f"Queued UI update for puzzle index {new_index}")
            except queue.Full:
                logging.error("UI queue is full, clearing and retrying")
                # Clear the queue and try again
                while not ui_queue.empty():
                    try:
                        ui_queue.get_nowait()
                    except queue.Empty:
                        break
                ui_queue.put_nowait({"type": "new_puzzle", "index": new_index})
            
            return {
                "status": "success", 
                "total": len(fen_list), 
                "mate_in": mate_in, 
                "index": new_index,
                "forced": force_add and not validate_fen(fen)
            }
        except ValueError as e:
            logging.error(f"Position validation failed for {fen}: {str(e)}")
            return {"status": "error", "reason": f"Position validation failed: {str(e)}"}
            
    except Exception as e:
        logging.error(f"Error in /add_puzzle: {traceback.format_exc()}")
        return {"status": "error", "reason": str(e)}


def periodic_refresh():
    """Process all pending messages from the API queue."""
    try:
        # Process all available messages, not just one
        messages_processed = 0
        while messages_processed < 10:  # Limit to prevent infinite loop
            try:
                msg = ui_queue.get_nowait()
                if isinstance(msg, dict) and msg.get("type") == "new_puzzle":
                    idx = int(msg["index"])
                    logging.info(f"Processing new puzzle request for index {idx}")
                    if chess_trainer:
                        chess_trainer.fen_index = idx
                        chess_trainer.load_puzzle()
                        logging.info(f"Successfully loaded puzzle {idx}")
                    else:
                        logging.warning("chess_trainer not initialized yet")
                messages_processed += 1
            except queue.Empty:
                break
            except Exception as e:
                logging.error(f"Error processing queue message: {e}")
                break
                
    except Exception as e:
        logging.error(f"Error in periodic_refresh: {e}")

    # Schedule next refresh
    if root:
        root.after(300, periodic_refresh)


def start_api():
    uvicorn.run(app, host="0.0.0.0", port=9756)


if __name__ == "__main__":
    threading.Thread(target=start_api, daemon=True).start()
    root = tk.Tk()
    chess_trainer = ChessTrainer(root, fen_list)
    periodic_refresh()
    root.mainloop()