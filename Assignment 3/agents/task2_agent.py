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


class Task2Agent(BaseAgent):
    def __init__(self, name="Task2Agent"):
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
        ordered_moves = self._order_moves(legal_moves, chess_obj, my_turn)
        for move in ordered_moves[:5]:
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
            ordered_moves = self._order_moves(legal_moves, chess_obj, my_turn)
            for move in ordered_moves[:5]:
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
            ordered_moves = self._order_moves(legal_moves, chess_obj, my_turn)
            for move in ordered_moves[:5]:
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
    
    def _score_child_move(self, move, chess_obj, my_turn):
        (i, j), (dx, dy), promotion = move
        dest_i = i + dx
        dest_j = j + dy

        score = 0.0

        # immediate capture on the destination (look at original board)
        target = chess_obj.any_piece_at(dest_i, dest_j)
        if target and target != -1:
            tgt_piece_type, tgt_color = target
            # reward capturing opponent pieces only
            if tgt_color != chess_obj.turn:
                score +=  PIECE_VALUES.get(tgt_piece_type, 0)

        # promotion bonus
        if promotion is not None and promotion != -1:
            score += 2

        # simulate move on a quick copy to check for checks and mobility
        sim = chess_obj.copy()
        sim.make_move(i, j, dx, dy, promotion)

        # check if we are delivering check: set a simulation where it's our side to move
        # our side at the sim's perspective is the side that just moved; find the opponent king
        opp_turn = 1 - my_turn
        king_pos = sim.find_king(opp_turn)  # (i,j) of opponent king

        # Build moves for the side that just moved (our side) and see if any move attacks king_pos
        # To compute moves of the side that just moved, set turn to the mover's turn
        sim2 = sim.copy()
        sim2.turn = my_turn
        pm, prm = sim2.legal_moves()
        my_moves_after = piece_matrix_to_legal_moves(pm, prm)

        # test if any move's destination equals king_pos
        is_check = False
        for (si, sj), (mdx, mdy), _ in my_moves_after:
            if (si + mdx, sj + mdy) == king_pos:
                is_check = True
                break
        if is_check:
            score += 0.6

        # Mobility after our move (how many moves we have next)
        my_mobility = len(my_moves_after)
        # measure opponent mobility too
        sim3 = sim.copy()
        sim3.turn = opp_turn
        pm_opp, prm_opp = sim3.legal_moves()
        opp_mobility = len(piece_matrix_to_legal_moves(pm_opp, prm_opp))

        score += 0.1 * (my_mobility - opp_mobility)
        score += random.random() * 1e-6 # randomizer for tie breaker
        return score


    def _order_moves(self, legal_moves, chess_obj, my_turn):
        # quick cheap classification: capture/promotion first without full simulate
        scored = []
        cheap_captures = []
        rest = []
        for mv in legal_moves:
            (i, j), (dx, dy), promotion = mv
            dest = (i + dx, j + dy)
            target = chess_obj.any_piece_at(dest[0], dest[1])
            if (promotion is not None and promotion != -1) or (target and target != -1 and target[1] != chess_obj.turn):
                # immediate capture or promotion -> high priority, score with full heuristic
                cheap_captures.append(mv)
            else:
                rest.append(mv)

        # score captures/promotions first
        for mv in cheap_captures:
            s = self._score_child_move(mv, chess_obj, my_turn)
            scored.append((s, mv))

        for mv in rest:
            s = self._score_child_move(mv, chess_obj, my_turn)
            scored.append((s, mv))

        # sort descending by score (best first)
        scored.sort(key=lambda x: x[0], reverse=True)
        ordered = [mv for (_, mv) in scored]
        return ordered

    #----------------Util Functions-----------------------
    def _make_and_record(self, chess_obj, i, j, dx, dy, promotion):
        record = chess_obj.copy()
        chess_obj.make_move(i, j, dx, dy, promotion)
        return record
    
    def _undo_move(self, chess_obj, record):
        chess_obj.__dict__.update(record.__dict__)


    def reset(self,): ...
