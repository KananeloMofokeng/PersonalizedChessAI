import streamlit as st
import chess
import chess.svg
import torch
import torch.nn as nn
import random
import os
import time
import base64

# --- 1. DEFINE THE BRAIN ---
class ChessNet(nn.Module):
    def __init__(self):
        super(ChessNet, self).__init__()
        self.fc1 = nn.Linear(768, 512)
        self.fc2 = nn.Linear(512, 256)
        self.fc3 = nn.Linear(256, 128)
        self.fc4 = nn.Linear(128, 1) 
    def forward(self, x):
        x = torch.relu(self.fc1(x))
        x = torch.relu(self.fc2(x))
        x = torch.relu(self.fc3(x))
        x = torch.sigmoid(self.fc4(x)) 
        return x

@st.cache_resource
def load_brain():
    if os.path.exists("my_brain.pt"):
        model = ChessNet()
        try:
            model.load_state_dict(torch.load("my_brain.pt", map_location=torch.device('cpu')))
            model.eval()
            return model
        except: pass
    return None

model = load_brain()

# --- 2. HELPER FUNCTIONS ---
def board_to_tensor(fen):
    board = chess.Board(fen)
    pieces = [chess.PAWN, chess.KNIGHT, chess.BISHOP, chess.ROOK, chess.QUEEN, chess.KING]
    layers = []
    for color in [chess.WHITE, chess.BLACK]:
        for p in pieces:
            layer = [0] * 64
            for i in list(board.pieces(p, color)):
                layer[i] = 1
            layers.extend(layer)
    return torch.tensor(layers, dtype=torch.float32)

def render_svg(board):
    svg = chess.svg.board(board=board, size=400)
    b64 = base64.b64encode(svg.encode('utf-8')).decode("utf-8")
    return f'<img src="data:image/svg+xml;base64,{b64}" width="400" height="400"/>'

# --- 3. THE HYBRID BRAIN (Network + Logic) ---

# Simple values for pieces (Pawn=100, Knight=320, etc.)
PIECE_VALUES = {
    chess.PAWN: 100,
    chess.KNIGHT: 320,
    chess.BISHOP: 330,
    chess.ROOK: 500,
    chess.QUEEN: 900,
    chess.KING: 20000
}

# "Piece-Square Tables" - Maps telling the AI where pieces prefer to be.
# E.g., Knights like the center, Pawns shouldn't move too fast, etc.
# These are simplified arrays (64 values).
PAWN_TABLE = [
    0,  0,  0,  0,  0,  0,  0,  0,
    50, 50, 50, 50, 50, 50, 50, 50,
    10, 10, 20, 30, 30, 20, 10, 10,
    5,  5, 10, 25, 25, 10,  5,  5,
    0,  0,  0, 20, 20,  0,  0,  0,
    5, -5,-10,  0,  0,-10, -5,  5,
    5, 10, 10,-20,-20, 10, 10,  5,
    0,  0,  0,  0,  0,  0,  0,  0
]

KNIGHT_TABLE = [
    -50,-40,-30,-30,-30,-30,-40,-50,
    -40,-20,  0,  0,  0,  0,-20,-40,
    -30,  0, 10, 15, 15, 10,  0,-30,
    -30,  5, 15, 20, 20, 15,  5,-30,
    -30,  0, 15, 20, 20, 15,  0,-30,
    -30,  5, 10, 15, 15, 10,  5,-30,
    -40,-20,  0,  5,  5,  0,-20,-40,
    -50,-40,-30,-30,-30,-30,-40,-50,
]

def get_classic_score(board):
    """Calculates a score based on material and piece activity."""
    score = 0
    
    # 1. Material Count
    for color in [chess.WHITE, chess.BLACK]:
        material = 0
        for piece_type in PIECE_VALUES:
            # Count pieces
            count = len(board.pieces(piece_type, color))
            material += count * PIECE_VALUES[piece_type]
            
            # Position Bonus (Simplified: Only for Pawns/Knights for speed)
            if piece_type == chess.PAWN:
                for sq in board.pieces(piece_type, color):
                    # Flip index for Black
                    idx = sq if color == chess.WHITE else 63 - sq
                    material += PAWN_TABLE[idx]
            elif piece_type == chess.KNIGHT:
                for sq in board.pieces(piece_type, color):
                    idx = sq if color == chess.WHITE else 63 - sq
                    material += KNIGHT_TABLE[idx]
        
        # Add to total (White adds, Black subtracts)
        if color == chess.WHITE: score += material
        else: score -= material
        
    return score

def evaluate_board(board):
    """
    HYBRID SCORE:
    - 40% TycoTal's Intuition (Neural Net)
    - 60% Classic Chess Rules (Material + Positioning)
    """
    # 1. Get Neural Net Score (0.0 to 1.0)
    if model:
        tensor = board_to_tensor(board.fen())
        nn_score = model(tensor).item()
        # Scale it up to match "Pawn Value" (roughly -1000 to +1000)
        nn_score = (nn_score - 0.5) * 2000 
    else:
        nn_score = 0

    # 2. Get Classic Score (Material difference)
    classic_score = get_classic_score(board)

    # 3. Combine them
    # If it's Black's turn, we flip the perspective so "Higher is Better" for the search
    total_score = (0.55 * nn_score) + (0.45 * classic_score)
    
    if board.turn == chess.BLACK:
        return -total_score
    return total_score

def get_smart_move(board, depth=3):
    """Minimax Search with Hybrid Evaluation."""
    best_move = None
    best_value = -float('inf')
    alpha = -float('inf')
    beta = float('inf')
    
    # Sort moves: Check captures first (Makes the search smarter/faster)
    moves = list(board.legal_moves)
    moves.sort(key=lambda m: board.is_capture(m), reverse=True)
    
    for move in moves:
        board.push(move)
        
        if board.is_checkmate():
            board.pop()
            return move, "Checkmate!"
            
        # Call recursive search
        score = -minimax(board, depth - 1, -beta, -alpha)
        
        board.pop()
        
        if score > best_value:
            best_value = score
            best_move = move
            
        alpha = max(alpha, score)
    
    return best_move, f"Hybrid Depth {depth} | Score: {best_value:.0f}"

def minimax(board, depth, alpha, beta):
    if depth == 0 or board.is_game_over():
        return evaluate_board(board)
    
    best_value = -float('inf')
    
    # Optimization: Order moves to check captures first
    moves = list(board.legal_moves)
    # Simple ordering heuristic: Captures are usually interesting
    moves.sort(key=lambda m: board.is_capture(m), reverse=True)

    for move in moves:
        board.push(move)
        score = -minimax(board, depth - 1, -beta, -alpha)
        board.pop()
        
        best_value = max(best_value, score)
        alpha = max(alpha, score)
        if alpha >= beta:
            break
            
    return best_value
# --- 4. THE UI ---
st.title("♟️ TycoTal's Smart Clone")
st.markdown("<b>Status:</b> Running Pure Python (High Stability)", unsafe_allow_html=True)

if 'board' not in st.session_state: st.session_state.board = chess.Board()
board = st.session_state.board

st.markdown(render_svg(board), unsafe_allow_html=True)

# User Input
with st.form(key='move_form', clear_on_submit=True):
    move_str = st.text_input("Enter your move (e.g., e2e4):")
    if st.form_submit_button('Make Move') and move_str:
        try:
            try: move = board.parse_san(move_str)
            except: move = board.parse_uci(move_str)
            
            if move in board.legal_moves:
                board.push(move)
                st.rerun()
            else: st.error("Illegal move.")
        except: st.error("Invalid move.")

# AI Turn
if board.turn == chess.BLACK and not board.is_game_over():
    with st.spinner("Calculating best move..."):
        # We use depth=2 for speed. You can try depth=3 but it might be slow.
        ai_move, reason = get_smart_move(board, depth=2)
        if ai_move:
            board.push(ai_move)
            st.info(f"AI played: {ai_move} ({reason})")
            st.rerun()