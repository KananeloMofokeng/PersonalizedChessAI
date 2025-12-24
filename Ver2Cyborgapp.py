import streamlit as st
import chess
import chess.svg
import torch
import torch.nn as nn
import random
import os
import time
import base64

# --- 1. CONFIG MUST BE FIRST (The Fix) ---
st.set_page_config(page_title="TycoTal Clone", layout="wide")

# --- 2. DEFINE THE BRAIN ---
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

# --- 3. EVALUATION LOGIC (Hybrid) ---
PIECE_VALUES = {
    chess.PAWN: 100, chess.KNIGHT: 320, chess.BISHOP: 330,
    chess.ROOK: 500, chess.QUEEN: 900, chess.KING: 20000
}

# Simplified Tables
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

def get_classic_score(board):
    score = 0
    for color in [chess.WHITE, chess.BLACK]:
        material = 0
        for piece_type in PIECE_VALUES:
            count = len(board.pieces(piece_type, color))
            material += count * PIECE_VALUES[piece_type]
            if piece_type == chess.PAWN:
                for sq in board.pieces(piece_type, color):
                    idx = sq if color == chess.WHITE else 63 - sq
                    material += PAWN_TABLE[idx]
        if color == chess.WHITE: score += material
        else: score -= material
    return score

def evaluate_board(board):
    # Hybrid: 40% Neural Net, 60% Material Logic
    if model:
        tensor = board_to_tensor(board.fen())
        nn_score = model(tensor).item()
        nn_score = (nn_score - 0.5) * 2000 
    else:
        nn_score = 0

    classic_score = get_classic_score(board)
    total_score = (0.55 * nn_score) + (0.45 * classic_score)
    
    # Return absolute score (Positive = White Winning, Negative = Black Winning)
    return total_score

def minimax(board, depth, alpha, beta, maximizing_player):
    if depth == 0 or board.is_game_over():
        return evaluate_board(board)
    
    moves = list(board.legal_moves)
    # Order moves: Captures first for speed
    moves.sort(key=lambda m: board.is_capture(m), reverse=True)

    if maximizing_player: # White
        max_eval = -float('inf')
        for move in moves:
            board.push(move)
            eval = minimax(board, depth - 1, alpha, beta, False)
            board.pop()
            max_eval = max(max_eval, eval)
            alpha = max(alpha, eval)
            if beta <= alpha: break
        return max_eval
    else: # Black
        min_eval = float('inf')
        for move in moves:
            board.push(move)
            eval = minimax(board, depth - 1, alpha, beta, True)
            board.pop()
            min_eval = min(min_eval, eval)
            beta = min(beta, eval)
            if beta <= alpha: break
        return min_eval

def get_smart_move(board, depth=3):
    best_move = None
    
    # If it's White's turn, we want to Maximize score. If Black, Minimize.
    maximizing = (board.turn == chess.WHITE)
    best_val = -float('inf') if maximizing else float('inf')
    
    moves = list(board.legal_moves)
    moves.sort(key=lambda m: board.is_capture(m), reverse=True)
    
    alpha = -float('inf')
    beta = float('inf')

    for move in moves:
        board.push(move)
        if board.is_checkmate():
            board.pop()
            return move, "Checkmate!"
        
        # Calculate value
        val = minimax(board, depth - 1, alpha, beta, not maximizing)
        board.pop()
        
        if maximizing:
            if val > best_val:
                best_val = val
                best_move = move
            alpha = max(alpha, val)
        else:
            if val < best_val:
                best_val = val
                best_move = move
            beta = min(beta, val)
            
    return best_move, best_val

# --- 4. UI COMPONENTS ---

def render_svg(board):
    svg = chess.svg.board(board=board, size=400)
    b64 = base64.b64encode(svg.encode('utf-8')).decode("utf-8")
    return f'<img src="data:image/svg+xml;base64,{b64}" width="100%"/>'

def render_eval_bar(score):
    """
    Renders a 'Tug of War' bar based on score.
    Score roughly ranges -1000 to 1000.
    """
    # Sigmoid-like clamp to convert -1000..1000 to 0..100%
    if score > 10000: score = 2000
    if score < -10000: score = -2000
    
    percentage = 50 + (score / 20)
    percentage = max(5, min(95, percentage)) # Clamp between 5% and 95%
    
    color = "#4CAF50" if score > 0 else "#FF5252" # Green for White adv, Red for Black adv
    
    bar_html = f"""
    <div style="
        width: 100%; 
        height: 20px; 
        background-color: #333; 
        border-radius: 10px; 
        margin-bottom: 10px; 
        position: relative;
        overflow: hidden;">
        <div style="
            width: {percentage}%; 
            height: 100%; 
            background-color: {color}; 
            transition: width 0.5s;">
        </div>
        <div style="
            position: absolute; 
            top: 0; 
            width: 100%; 
            text-align: center; 
            color: white; 
            font-size: 12px; 
            line-height: 20px; 
            font-weight: bold;
            text-shadow: 1px 1px 2px black;">
            {score:.0f} cp
        </div>
    </div>
    """
    return bar_html

# --- 5. MAIN APP ---

st.title("♟️ TycoTal's Clone")

if 'board' not in st.session_state: st.session_state.board = chess.Board()
board = st.session_state.board

# Layout: Two Columns
col1, col2 = st.columns([1.5, 1])

with col1:
    # 1. EVAL BAR
    current_eval = evaluate_board(board)
    st.markdown(render_eval_bar(current_eval), unsafe_allow_html=True)
    
    # 2. CHESS BOARD
    st.markdown(render_svg(board), unsafe_allow_html=True)

    # 3. CONTROLS
    with st.form(key='move_form', clear_on_submit=True):
        move_str = st.text_input("Enter Move (e.g., e4, Nf3):", key="input")
        if st.form_submit_button('Make Move') and move_str:
            try:
                try: move = board.parse_san(move_str)
                except: move = board.parse_uci(move_str)
                
                if move in board.legal_moves:
                    board.push(move)
                    st.rerun()
                else: st.error("Illegal move.")
            except: st.error("Invalid move.")

    if st.button("New Game"):
        st.session_state.board = chess.Board()
        st.rerun()

with col2:
    st.subheader("📜 Move History")
    
    # We need a copy of the board to generate the log safely
    log_board = board.copy()
    while log_board.move_stack: log_board.pop() # Go to start
    
    # Replay moves to build string
    log_text = ""
    for i, move in enumerate(board.move_stack):
        if i % 2 == 0:
            log_text += f"**{(i//2)+1}.** {log_board.san(move)} "
        else:
            log_text += f"{log_board.san(move)}  \n"
        log_board.push(move)
        
    st.markdown(
        f"""
        <div style="height: 400px; overflow-y: auto; background-color: #f0f2f6; padding: 10px; border-radius: 5px; color: black;">
            {log_text}
        </div>
        """, 
        unsafe_allow_html=True
    )

    st.write("---")
    st.caption(f"**Current Eval:** {current_eval:.0f}")
    if model: st.success("🧠 Brain: Active")
    else: st.warning("🧠 Brain: Missing")

# --- AI TURN ---
if board.turn == chess.BLACK and not board.is_game_over():
    with st.spinner("Clone is thinking..."):
        ai_move, score = get_smart_move(board, depth=3)
        if ai_move:
            board.push(ai_move)
            st.rerun()