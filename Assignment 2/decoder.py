import sys
import argparse
import re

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

# Generates states given threshold 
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

# Parses policy file 
def parse_policy_file(path):
    actions = []
    with open(path, 'r') as f:
        for line in f:
            line = line.strip()
            if not line:
                continue 
            parts = line.split()
            action = int(parts[-1]) # take the action from the second token
            actions.append(action)
    return actions

# Parses the test case file 
def parse_testcase_file(path):
    with open(path, 'r') as f:
        lines = [line.strip() for line in f]
        threshold = int(lines[1])
        bonus = int(lines[2])
        sequence = [int(x) for x in lines[3].split()]

        instances = lines[5:15]
        return threshold, bonus, sequence, instances
    
# Helper function to parse the cards in the instances given in the testcase
# Given <value><suit> token returns the card index
def parse_card_token(token):
    token = token.strip().upper()

    card_value = int(token[:-1])

    # Determine suit (H for hearts, D for diamonds)
    if 'H' in token:
        suit = 'H'
    elif 'D' in token:
        suit = 'D'

    # Compute index: 0–12 for hearts, 13–25 for diamonds
    index = (card_value - 1) if suit == 'H' else 13 + (card_value - 1)
    return index

# Helper function to convert the testcase instance into a hand - which in turn gives us the state
def parse_instance(instance):
    tokens = instance.strip().split()
    hand = []
    for token in tokens:
        hand.append(parse_card_token(token))
    return tuple(sorted(hand))
    

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--value_policy", required=True, help="Value+policy file produced by planner")
    parser.add_argument("--testcase", required=True, help="Testcase file with same header as encoder + instances")
    args = parser.parse_args()

    actions = parse_policy_file(args.value_policy)
    threshold, bonus, seq, inst_lines = parse_testcase_file(args.testcase)


    # reconstruct state mapping
    states = generate_states(threshold)
    state_to_index = {s: i for i, s in enumerate(states)}

    # for each instance line produce action
    for line in inst_lines:
        hand = parse_instance(line)
        state_index = state_to_index[hand]
        print(int(actions[state_index]))


if __name__ == "__main__":
    main()