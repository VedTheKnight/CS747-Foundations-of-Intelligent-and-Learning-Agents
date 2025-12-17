import argparse
import numpy as np
import pulp 


# ---------- Helper functions ----------
# Parses the MDP file to obtain the details of the MDP
def parse_mdp(path):
    S, A, terminals, transitions, mdptype, gamma = None, None, set(), {}, None, None

    with open(path, 'r') as f:
        for line in f:
            line = line.strip()
            if not line:
                continue 
            parts = line.split()

            if parts[0] == "numStates":
                S = int(parts[1])
            elif parts[0] == "numActions":
                A = int(parts[1])
            elif parts[0] == "end":
                for token in parts[1:]:
                    if token.strip() != "":
                        terminals.add(int(token))
            elif parts[0] == "transition":
                s1 = int(parts[1])
                a = int(parts[2])
                s2 = int(parts[3])
                r = float(parts[4])
                p = float(parts[5])
                key = (s1, a)
                if key not in transitions:
                    transitions[key] = []
                transitions[key].append((s2, r, p))

            elif parts[0] == "mdptype":
                mdptype = parts[1]
            elif parts[0] == "discount":
                gamma = float(parts[1])
            else:
                continue

    return S, A, terminals, transitions, mdptype, gamma

# Evaluates a deterministic policy 
def policy_evaluation(S, A, terminals, transitions, gamma, policy):
    
    # Initialize the transition matrix and reward vector under pi
    P_pi = np.zeros((S,S), dtype=float)
    R_pi = np.zeros(S, dtype=float)
    
    for s in range(S):
        if s in terminals:
            continue 

        a = policy[s]
        key = (s,a)

        if key not in transitions:
            P_pi[s,s] = 1.0 
            R_pi[s] = 0.0
            continue 

        for (s2,r,p) in transitions[key]:
            P_pi[s,s2] += p
            R_pi[s] += p*r

    # Now that we have setup the matrices, we can define the following system of equations : V - gamma*P_pi*V = R_pi
    A = np.eye(S) - gamma*P_pi
    b = R_pi

    # Enforce V[s] = 0 for terminal states 
    for s in terminals:
        if s == -1:
            continue 
        A[s,:] = 0
        A[s,s] = 1.0
        b[s] = 0.0

    try:
        V = np.linalg.solve(A, b)
    except np.linalg.LinAlgError:
        V, *_ = np.linalg.lstsq(A, b, rcond=None)
    return V

# Solves an MDP using howard's policy iteration 
def howards_policy_iteration(S, A, terminals, transitions, gamma):

    # initialize the policy arbitarily, we pick action 0 for all states 
    policy = np.zeros(S, dtype = int)
    for s in terminals: 
        if s == -1:
            continue 
        policy[s] = 0 
    max_iterations = 1000

    for iteration in range(max_iterations):
        V = policy_evaluation(S,A,terminals,transitions, gamma, policy)
        policy_stable = True
        
        for s in range(S):
            if s in terminals: 
                continue 

            old_action = policy[s]
            action_values = np.full(A, -np.inf)

            for a in range(A):
                key = (s,a)
                if key in transitions:
                    action_values[a] = sum(p * (r + gamma*V[s2]) for (s2, r, p) in transitions[key])

            best_action = int(np.argmax(action_values))
            policy[s] = best_action

            if best_action != old_action:
                policy_stable = False
            
        if policy_stable:
            break
    return V, policy

# Solves an MDP using linear programming to return the value function V
def lp_solve(S, A, terminals, transitions, gamma):
    problem = pulp.LpProblem("BELLMAN_LP", pulp.LpMinimize)
    V = {s: pulp.LpVariable(f"V_{s}", lowBound=None, upBound=None, cat="Continuous") for s in range(S)} # Creates LP variables for each state, real valued unbounded
    
    problem += pulp.lpSum([V[s] for s in range(S)]) # define the objective function

    # define the constraints
    for s in range(S):
        if s in terminals:
            problem += V[s] == 0
            continue

        for a in range(A):
            if (s,a) not in transitions:
                continue 

            var_constraint = []
            const_constraint = 0.0
            for (s2, r, p) in transitions[(s,a)]:
                var_constraint.append(p*gamma*V[s2])
                const_constraint += p*r

            problem += V[s] >= const_constraint + pulp.lpSum(var_constraint)

    problem.solve(pulp.PULP_CBC_CMD(msg = False))

    V_star = np.array([pulp.value(V[s]) for s in range(S)], dtype=float)
    return V_star

# Given the value function obtained from lp_solve, solves for the policy
def policy_from_values(S, A, terminals, transitions, gamma, V):
    
    policy = np.zeros(S, dtype=int)

    for s in range(S):
        if s in terminals: 
            policy[s] = 0
            continue 

        options = np.zeros(A)
        for a in range(A):
            if (s,a) not in transitions:
                continue 
            for (s2,r,p) in transitions[(s,a)]:
                options[a] += p * (r + gamma * V[s2])
        
        policy[s] = int(np.argmax(options))
    
    return policy

# function that reads the policy file for the policy evaluation mode
def read_policy_file(path, S):
    policy = []
    with open(path, 'r') as f:
        for line in f:
            line = line.strip()
            if line:
                policy.append(int(line))
    return policy


# ---------- Main Execution ----------

def main():
    parser = argparse.ArgumentParser(description="MDP Planner Template")
    parser.add_argument("--mdp", required=True, help="Path to MDP file")
    parser.add_argument("--algorithm", choices=['hpi', 'lp'], default='lp',
                        help="Algorithm to use (default: lp)")
    parser.add_argument("--policy", help="Evaluate a given policy file instead of computing optimal")

    args = parser.parse_args()

    # Parse MDP
    S, A, terminals, transitions, mdptype, gamma = parse_mdp(args.mdp)
     
    # Policy evaluation mode
    if args.policy is not None:
        policy = read_policy_file(args.policy, S)
        V = policy_evaluation(S, A, terminals, transitions, gamma, policy)
        for s in range(S):
            print(f"{V[s]:.6f} {policy[s]}")
        return

    # Compute optimal policy & value
    if args.algorithm == 'hpi':
        V, policy = howards_policy_iteration(S, A, terminals, transitions, gamma)
    elif args.algorithm == 'lp':
        V = lp_solve(S, A, terminals, transitions, gamma)
        policy = policy_from_values(S, A, terminals, transitions, gamma, V)

    # Output in required format
    for s in range(S):
        print(f"{V[s]:.6f} {policy[s]}")


if __name__ == "__main__":
    main()