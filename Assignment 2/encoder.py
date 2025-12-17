import sys
import argparse

# Helper functions for cards
# Cards are enumerated as 1H, 2H, ... 13H, 1D, 2D, ...13D
def card_value(card_index):
    return (card_index%13)+1

# Converts the in game action to the card index we are swapping
# Takes input a value from 1-26 and returns one from 0-25
def action_to_card_index(action):
    if 1 <= action <= 26:
        return action - 1
    return None

# Read game config file 
def read_game_config(path):
    with open(path, 'r') as f:
        lines = [ln.strip() for ln in f if ln.strip() != '']
        threshold = int(lines[1])
        bonus = int(lines[2])
        sequence = [int(x) for x in lines[3].split()]

    return threshold, bonus, sequence

# generates states given threshold 
def generate_states(threshold):
    states = []
    def dfs(start, hand, sum):
        states.append(tuple(hand))
        # we iterate over all the possible hands cards
        for i in range(start, 26):
            value = card_value(i)
            if(sum + value >= threshold):
                continue # we ignore as adding this card would lead to a terminal state(bust) which we don't store as a non-terminal state
            hand.append(i)
            dfs(i+1, hand, sum+value)
            hand.pop()

    dfs(0, [], 0)
    return states

# Given the game configuration details, write the mdp config file
def write_mdp(threshold, bonus, sequence):
    
    # we first enumerate all states, storing each of them as a sorted tuple 
    states = generate_states(threshold) # contains the hands as sorted tuples 
    state_to_index = {s: i for i, s in enumerate(states)}
    terminal_index = len(states)  # we define a single absorbing terminal state
    numStates = len(states) + 1
    numActions = 28  # number of game actions 1+26+1: 0 for add, 1-26 for possible swaps and 27 for stop

    # start filling in the output 
    out = []
    out.append(f"numStates {numStates}")
    out.append(f"numActions {numActions}")
    out.append(f"end {terminal_index}")


    # now enumerate the transitions and rewards for each transition state for every possible action
    all_cards = set(range(26))

    for state_index, hand in enumerate(states):
        hand_set = set(hand)
        sum_hand = sum(card_value(c) for c in hand)
        deck = all_cards - hand_set

        # Action 0: Add
        if len(deck) == 0:
            out.append(f"transition {state_index} 0 {state_index} 0.0 1.0") # edge case where if the deck is empty, we add a self-loop
        else:
            # we must add a transition for every possible top card 
            for card in sorted(deck):
                p = 1.0/len(deck)
                new_sum = sum_hand + card_value(card)

                if new_sum >= threshold: # in case we bust, we give zero reward and go to the terminal state
                    out.append(f"transition {state_index} 0 {terminal_index} 0.0 {p:.16f}")
                else:
                    new_hand = tuple(sorted(list(hand) + [card]))
                    new_hand_index = state_to_index[new_hand]
                    out.append(f"transition {state_index} 0 {new_hand_index} 0.0 {p:.16f}")

        # Action 1 - 26: Swap a specific card 
        for action in range(1,27):
            card_index = action_to_card_index(action)
            # invalid swap or nothing left to draw then not a valid action, just add a self loop
            if card_index not in hand_set:
                out.append(f"transition {state_index} {action} {state_index} -1.0 1.0") # penalize invalid swaps because dont want to get stuck
            elif len(deck) == 0:
                out.append(f"transition {state_index} {action} {state_index} 0.0 1.0")
            else:
                # Remove the card from the hand and draw a random card from the deck
                for card in sorted(deck):
                    p = 1.0/len(deck)
                    new_hand_list = [x for x in hand if x != card_index]
                    new_hand_list.append(card)
                    new_hand = tuple(sorted(new_hand_list))
                    new_sum = sum(card_value(x) for x in new_hand_list)

                    if new_sum >= threshold: # in case we bust, we give zero reward and go to the terminal state
                        out.append(f"transition {state_index} {action} {terminal_index} 0.0 {p:.16f}")
                    else:
                        new_hand_index = state_to_index[new_hand]
                        out.append(f"transition {state_index} {action} {new_hand_index} 0.0 {p:.16f}")

        # Action 27: Stop
        cards_present = set(card_value(card) for card in list(hand_set))
        if all(x in cards_present for x in sequence):
            reward = float(sum_hand + bonus)
            out.append(f"transition {state_index} 27 {terminal_index} {reward} 1.0")
        else:
            reward = float(sum_hand)
            out.append(f"transition {state_index} 27 {terminal_index} {reward} 1.0")
    
    out.append("mdptype episodic")
    out.append("discount 1.0")
    for line in out:
        print(line)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--game_config", required=True, help="Path to game config file")
    args = parser.parse_args()

    threshold, bonus, sequence = read_game_config(args.game_config)
    write_mdp(threshold, bonus, sequence)


if __name__ == "__main__":
    main()