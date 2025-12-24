import chess
import chess.pgn
import random
import sys
import os

class RepertoireClone:
    def __init__(self, pgn_file):
        self.move_db = {}
        self.total_games = 0
        self.load_games(pgn_file)

    def load_games(self, pgn_file):
        if not os.path.exists(pgn_file):
            print(f"❌ Error: File '{pgn_file}' not found.")
            sys.exit(1)

        print(f"📖 Reading games from {pgn_file}... (this might take a moment)")
        
        with open(pgn_file) as f:
            while True:
                game = chess.pgn.read_game(f)
                if game is None: break
                
                self.total_games += 1
                
                # Check if you played White or Black in this game
                # (You'll need to update 'YourUsername' below later)
                white_player = game.headers.get("White", "?")
                black_player = game.headers.get("Black", "?")
                
                board = game.board()
                
                for move in game.mainline_moves():
                    # Create a unique ID for the current board position (FEN)
                    # We only store the piece placement + turn color
                    fen_signature = board.fen().split(" ")[0] + " " + board.fen().split(" ")[1]
                    
                    if fen_signature not in self.move_db:
                        self.move_db[fen_signature] = []
                    
                    # Store the move
                    self.move_db[fen_signature].append(move)
                    
                    # Apply move to advance board
                    board.push(move)

        print(f"✅ Learned from {self.total_games} games.")
        print(f"🧠 Memorized {len(self.move_db)} unique positions.")

    def get_my_move(self, board):
        """
        Returns a move that YOU have played in this position.
        If you played multiple different moves, it picks one based on how often you played it.
        """
        fen_signature = board.fen().split(" ")[0] + " " + board.fen().split(" ")[1]
        
        if fen_signature in self.move_db:
            possible_moves = self.move_db[fen_signature]
            chosen_move = random.choice(possible_moves)
            return chosen_move
        else:
            return None

# --- Main Interaction Loop ---
if __name__ == "__main__":
    # 1. Initialize the Clone
    pgn_filename = "my_games.pgn" # Ensure this matches your downloaded file
    clone = RepertoireClone(pgn_filename)

    # 2. Start a dummy game against your clone
    board = chess.Board()
    
    print("\n--- Playing against your Clone (You are White, Clone is Black) ---")
    print("Type your move in SAN (e.g., e4, Nf3) or 'quit' to exit.")

    while not board.is_game_over():
        print(f"\n{board}")
        
        # Human Move (White)
        user_move = input("\nYour move: ")
        if user_move.lower() == 'quit': break
        
        try:
            board.push_san(user_move)
        except ValueError:
            print("❌ Illegal move. Try again.")
            continue

        # Clone Move (Black)
        if board.is_game_over(): break
        
        print("Clone is thinking...")
        clone_move = clone.get_my_move(board)
        
        if clone_move:
            print(f"🤖 Clone plays: {board.san(clone_move)} (mimicking you!)")
            board.push(clone_move)
        else:
            print("🤖 Clone: 'I have never reached this position before!'")
            print("(The clone defaults to a random legal move here for now)")
            import random
            random_move = random.choice(list(board.legal_moves))
            board.push(random_move)