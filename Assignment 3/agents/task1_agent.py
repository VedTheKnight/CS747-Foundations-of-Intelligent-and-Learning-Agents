from minichess.chess.fastchess import Chess
from .base_agent import BaseAgent
import math
import random
from minichess.chess.fastchess_utils import piece_matrix_to_legal_moves

PIECE_VALUES = {
    0: 1,      # Pawn
    1: 3,      # Knight
    2: 3,      # Bishop
    3: 5,      # Rook
    4: 9,      # Queen
}

class Task1Agent(BaseAgent):
    def __init__(self, name="Task1Agent"):
        super().__init__(name)

    def move(self, chess_obj:Chess):
        """
        Choose and return (i,j),(dx,dy),promotion tuple
        """
        if not chess_obj.has_legal_moves:
            return None
        
        moves, proms = chess_obj.legal_moves()
        legal_moves = piece_matrix_to_legal_moves(moves, proms)

        best_value = -math.inf
        best_move = None
        my_turn = chess_obj.turn

        for move in legal_moves:
            (i, j), (dx, dy), promotion = move
            record = self._make_and_record(chess_obj, i,j,dx,dy,promotion)
            value = self._ev_after_opponent(chess_obj, my_turn)
            self._undo_move(chess_obj, record)

            if value >= best_value:
                best_value = value
                best_move = move
        return best_move

    # Give the EV of the move over the random moves of the opponent
    def _ev_after_opponent(self, chess_obj, my_turn):
        res = chess_obj.game_result()
        if res is not None:
            if res == 0:  # draw
                return 0
            if my_turn == 1:  # win or loss
                return 10000 if res == 1 else -10000
            else:
                return 10000 if res == -1 else -10000

        moves, proms = chess_obj.legal_moves()
        legal_moves = piece_matrix_to_legal_moves(moves, proms)

        if not legal_moves:
            return 0  # stalemate / no moves

        # sample 10% of legal moves, but at least 1
        n = len(legal_moves)
        sample_k = max(1, int(0.1*math.ceil(n)))
        if sample_k >= n:
            sampled = legal_moves
        else:
            sampled = random.sample(legal_moves, sample_k)

        total = 0.0
        for move in sampled:
            (i, j), (dx, dy), promotion = move
            record = self._make_and_record(chess_obj, i, j, dx, dy, promotion)
            value = self._evaluate(chess_obj, my_turn)
            self._undo_move(chess_obj, record)
            total += value

        # return average over sampled replies (unbiased estimator of the true mean)
        return total / len(sampled)
    
    # Evaluate the position 
    def _evaluate(self, chess_obj, my_turn):
        score = 0.0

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
        if my_turn:   # white
            score = score
        else:         # black
            score = -score

        # Add bonus for piece activity - modelled by number of legal moves 
        moves, proms = chess_obj.legal_moves()
        legal_moves = piece_matrix_to_legal_moves(moves, proms)
        my_activity = len(legal_moves)

        chess_obj.turn = 1 - chess_obj.turn
        moves, proms = chess_obj.legal_moves()
        legal_moves = piece_matrix_to_legal_moves(moves, proms)
        opp_activity = len(legal_moves)
        chess_obj.turn = 1 - chess_obj.turn  # revert

        score += 0.1 * (my_activity - opp_activity)

        return score 


    # ----------------Util Functions-----------------------
    def _make_and_record(self, chess_obj, i, j, dx, dy, promotion):
        record = chess_obj.copy()
        chess_obj.make_move(i, j, dx, dy, promotion)
        return record
    
    def _undo_move(self, chess_obj, record):
        chess_obj.__dict__.update(record.__dict__)


    def reset(self,): ...
