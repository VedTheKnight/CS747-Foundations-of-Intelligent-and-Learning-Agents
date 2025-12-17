from minichess.chess.fastchess import Chess
from .base_agent import BaseAgent
import random
import math
from minichess.chess.fastchess_utils import piece_matrix_to_legal_moves
import copy

PIECE_VALUES = {
    0: 1,      # Pawn
    1: 3,      # Knight
    2: 3,      # Bishop
    3: 5,      # Rook
    4: 9,      # Queen
}

class Task3Agent(BaseAgent):
    def __init__(self, name="Task3Agent"):
        super().__init__(name)
        self.max_depth = 4

    def move(self, chess_obj:Chess):
        if not chess_obj.has_legal_moves:
            return None
        
        moves, proms = chess_obj.legal_moves()
        legal_moves = piece_matrix_to_legal_moves(moves, proms)
        
        best_value = -math.inf
        best_move = None
        my_turn = chess_obj.turn

        alpha, beta = -math.inf, math.inf

        for move in legal_moves:
            (i, j), (dx, dy), promotion = move
            record = self._make_and_record(chess_obj, i,j,dx,dy,promotion)
            value = self._minimax(chess_obj, depth=self.max_depth - 1, alpha=alpha, beta=beta, maximizing=False, my_turn=my_turn)
            self._undo_move(chess_obj, record)

            if value > best_value:
                best_value = value
                best_move = move
            alpha = max(alpha, best_value)

        return best_move
    
    # Minimax with alpha beta pruning 
    def _minimax(self, chess_obj, depth, alpha, beta, maximizing, my_turn):
        res = chess_obj.game_result()
        if res is not None:
            if res == 0: # draw
                return 0
            if my_turn == 1: # win or loss
                return 10000 if res == 1 else -10000
            else:
                return 10000 if res == -1 else -10000

        if depth == 0:
            return self._evaluate(chess_obj, my_turn)
        
        moves, proms = chess_obj.legal_moves()
        legal_moves = piece_matrix_to_legal_moves(moves, proms)
        if not legal_moves:
            return 0 # must be stalemate - but res would already know it, just adding for redundancy
        
        if maximizing:
            value = -math.inf
            for move in legal_moves:
                (i, j), (dx, dy), promotion = move
                record = self._make_and_record(chess_obj, i, j, dx, dy, promotion)
                value = max(value, self._minimax(chess_obj, depth - 1, alpha, beta, False, my_turn))
                self._undo_move(chess_obj, record)
                alpha = max(alpha, value)
                if beta <= alpha:
                    break
            return value
        else:
            value = math.inf
            for move in legal_moves:
                (i, j), (dx, dy), promotion = move
                record = self._make_and_record(chess_obj, i, j, dx, dy, promotion)
                value = min(value, self._minimax(chess_obj, depth - 1, alpha, beta, True, my_turn))
                self._undo_move(chess_obj, record)
                beta = min(beta, value)
                if beta <= alpha:
                    break
            return value

    # Evaluation function - a combination of material, mobility, king safety (penalty if attacked), center control
    def _evaluate(self, chess_obj, my_turn):
        score = 0.0
        board_rows, board_cols = 5,4
        center_squares = {(2, 1), (2, 2)}  # central area in 5x4 mini-chess

        # Simple score valuation
        for i in range(5): # Rows
            for j in range(4): # Columns
                piece_info = chess_obj.any_piece_at(i, j)
                if not piece_info:
                    continue
                piece_type, color = piece_info
                if piece_type == -1:
                    continue
                val = PIECE_VALUES.get(piece_type, 0)
                if color == 1:  # white
                    score += val
                else:            # black
                    score -= val

                if (i,j) in center_squares:
                    score += 0.2 if color == 1 else -0.2

        if my_turn:   # white
            score = score
        else:         # black
            score = -score

        # Mobility (number of available moves)
        moves, proms = chess_obj.legal_moves()
        legal_moves = piece_matrix_to_legal_moves(moves, proms)
        my_mobility = len(legal_moves)

        chess_obj.turn = 1 - chess_obj.turn
        moves, proms = chess_obj.legal_moves()
        legal_moves = piece_matrix_to_legal_moves(moves, proms)
        opp_mobility = len(legal_moves)
        chess_obj.turn = 1 - chess_obj.turn  # revert

        score += 0.1 * (my_mobility - opp_mobility)

        return score

    #----------------Util Functions-----------------------
    def _make_and_record(self, chess_obj, i, j, dx, dy, promotion):
        record = chess_obj.copy()
        chess_obj.make_move(i, j, dx, dy, promotion)
        return record
    
    def _undo_move(self, chess_obj, record):
        chess_obj.__dict__.update(record.__dict__)

    ### Any other utility functions you want to define for your agent.
    def reset(self,): ...
