"""Student agent: edit ONLY this file."""
import sys
import math

from agents.agent import Agent
from store import register_agent
from helpers import (Move, get_valid_moves, execute_move, check_winner,
                     check_endgame, random_move, copy_state, top_view, check_move_validity, LINES)
from constants import *
import numpy as np
import time

class SearchTimeout(Exception):
    pass

@register_agent("student_agent")          # do not change this string
class StudentAgent(Agent):
    def __init__(self):
        """Set up your agent. This runs once per game, before the first move, and must finish
        within INIT_TIME_LIMIT seconds."""
        super().__init__()
        self.name = "StudentAgent"
        self.cache = {}

    def step(self, board, reserves, player, opponent):
        """Return the Move you want to play.

        Takes: board, reserves - your own copies of the current position.
               player, opponent - your player number (1 or 2) and the other one.
        Agent.step in agents/agent.py explains each argument and the time limit.
        """
        start = time.perf_counter()
        margin = 0.2
        # ALLOW_MOVES and WIN_LENGTH (from constants) are the rule flags of this game.
        # helpers.get_valid_moves / check_winner already respect them; your own
        # move generator and evaluation function must too.
        # TODO: replace with your search. Keep (time.perf_counter() - start) < STEP_TIME_LIMIT - margin.

        return iterative_deepening(board, reserves, player, opponent, start, margin, self.cache)


EXACT = 0
LOWER = -1
UPPER = 1
MAX_CACHE_SIZE = 100000

def iterative_deepening(board, reserves, player, opponent, start, margin, cache):
    moves = list(get_valid_moves(board, reserves, player))

    if not moves:
        return None

    best = moves[0]
    depth = 1
    deadline = start + STEP_TIME_LIMIT - margin

    r_key = hash_state(board, reserves, player, player, 0)
    r_entry = cache.get(r_key)

    if r_entry is not None:
        cached_move = r_entry[3]

        if cached_move in moves:
            best = cached_move

    while time.perf_counter() < deadline:
        moves.sort(key=lambda m: m != best)

        best_value = float(-math.inf)
        cur_best = best

        alpha = float(-math.inf)
        beta = float(math.inf)

        try:
            for m in moves:
                if time.perf_counter() >= deadline:
                    raise SearchTimeout()

                b, r = copy_state(board, reserves)
                execute_move(b, r, player, m)

                value = minimax(b, r, player, opponent, alpha, beta, False, depth - 1, deadline, 1, cache)

                if value > best_value:
                    best_value = value
                    cur_best = m

                alpha = max(alpha, best_value)

        except SearchTimeout:
            break

        best = cur_best

        cache[r_key] = (depth, best_value, EXACT, best)

        if len(cache) > MAX_CACHE_SIZE:
            cache.clear()

        depth += 1

    return best

WIN_SCORE = 100000

def minimax(board, reserves, player, opponent, alpha, beta, player_turn, depth, deadline, ply, cache):
    if time.perf_counter() >= deadline:
        raise SearchTimeout()

    last_mover = opponent if player_turn else player
    winner = check_winner(board, last_mover)

    if winner == player:
        return WIN_SCORE - ply

    elif winner == opponent:
        return -WIN_SCORE + ply

    if depth == 0:
        return evaluate_move(board, reserves, player, opponent)

    current_player = player if player_turn else opponent

    key = hash_state(board, reserves, current_player, player, ply)
    base_alpha = alpha
    base_beta = beta
    cached_move = None

    entry = cache.get(key)

    if entry is not None:
        cached_depth, cached_score, bound, cached_move = entry

        if cached_depth >= depth:
            if bound == EXACT:
                return cached_score

            elif bound == LOWER:
                alpha = max(alpha, cached_score)

            elif bound == UPPER:
                beta = min(beta, cached_score)

            if alpha >= beta:
                return cached_score

    moves = get_valid_moves(board, reserves, current_player)

    if not moves:
        if ALLOW_MOVES:
            winner = opponent if player_turn else player
            return WIN_SCORE - ply if winner == player else -WIN_SCORE + ply

        other_player = opponent if current_player == player else player

        if not get_valid_moves(board, reserves, other_player):
            return 0

        return minimax(board, reserves, player, opponent, alpha, beta, not player_turn, depth - 1, deadline, ply + 1, cache)

    if cached_move is not None and cached_move in moves:
        moves.sort(key=lambda m: m != cached_move)

    score = -math.inf if player_turn else math.inf

    best = None
    for m in moves:
        if time.perf_counter() >= deadline:
            raise SearchTimeout()

        b, r = copy_state(board, reserves)
        execute_move(b, r, current_player, m)

        cur = minimax(b, r, player, opponent, alpha, beta, not player_turn, depth - 1, deadline, ply + 1, cache)

        if player_turn:
            if cur > score:
                score = cur
                best = m

            alpha = max(alpha, score)

        else:
            if cur < score:
                score = cur
                best = m

            beta = min(beta, score)

        if beta <= alpha:
            break

    if score <= base_alpha:
        bound = UPPER

    elif score >= base_beta:
        bound = LOWER

    else:
        bound = EXACT

    cache[key] = (depth, score, bound, best)

    return score

LINE_WEIGHTS = [0, 1, 10, 100, 1000]
DEFENSE_MULTIPLIER = 1.5 #place a higher priority on blocking opponent winning states
SIZE_WEIGHTS = [0, 2, 5]
RESERVE_WEIGHTS = [1, 3, 7]

def evaluate_move(board, reserves, player, opponent):
    owners, sizes = top_view(board)
    score = 0.0

    for line in LINES[WIN_LENGTH]:
        cells = [owners[r, c] for r, c in line]

        #obstacle makes line unwinnable
        if OBSTACLE in cells:
            continue

        own = sum(cell == player for cell in cells)
        enemy = sum(cell == opponent for cell in cells)

        #unblocked friendly line
        if own > 0 and enemy == 0:
            score += LINE_WEIGHTS[own]

            for r, c in line:
                if owners[r, c] == player:
                    score += SIZE_WEIGHTS[sizes[r, c]]

        #unblocked opponent line
        elif enemy > 0 and own == 0:
            score -= DEFENSE_MULTIPLIER * LINE_WEIGHTS[enemy]

            for r, c in line:
                if owners[r, c] == opponent:
                    score -= SIZE_WEIGHTS[sizes[r, c]]

        #mixed line with one potentially gobblable enemy
        elif own > 0 and enemy == 1:
            for r, c in line:
                if owners[r, c] == opponent:
                    if sizes[r, c] < LARGE and reserves[player, LARGE] > 0:
                        score += 20

        #mixed line with one potentially gobblable friendly piece
        elif enemy > 0 and own == 1:
            for r, c in line:
                if owners[r, c] == player:
                    if sizes[r, c] < LARGE and reserves[opponent, LARGE] > 0:
                        score -= 20

    #reserve advantage
    for size in range(NUM_SIZES):
        score += (reserves[player, size] - reserves[opponent, size]) * RESERVE_WEIGHTS[size]

    return score

a
def hash_state(board, reserves, cur_player, player, ply):
    return board.tobytes(), reserves.tobytes(), cur_player, player, ply
