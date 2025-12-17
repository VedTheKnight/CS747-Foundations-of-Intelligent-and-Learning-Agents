"""
Task 3: Optimized KL-UCB Implementation

This file implements both standard and optimized KL-UCB algorithms for multi-armed bandits.
The optimized version aims to reduce computational overhead while maintaining good regret performance.
"""

import math
import numpy as np
import matplotlib.pyplot as plt

# ------------------ Base Algorithm Class ------------------

class Algorithm:
    def __init__(self, num_arms, horizon):
        self.num_arms = num_arms
        self.horizon = horizon
    
    def give_pull(self):
        raise NotImplementedError
    
    def get_reward(self, arm_index, reward):
        raise NotImplementedError

# ------------------ KL-UCB utilities ------------------
## You can define other helper functions here if needed
def kl_divergence(p, q):
    eps = 1e-12
    p = min(max(p, eps), 1 - eps)
    q = min(max(q, eps), 1 - eps)
    return p * math.log(p / q) + (1 - p) * math.log((1 - p) / (1 - q))

# ------------------ Optimized KL-UCB Algorithm ------------------

class KL_UCB_Optimized(Algorithm):
    """
    Optimized KL-UCB algorithm that reduces computation while maintaining identical regret.
    This implements a batched KL-UCB with exponential+binary search for safe pulls of the current best arm.
    """
    ## You can define other functions also in the class if needed
    
    def __init__(self, num_arms, horizon):
        super().__init__(num_arms, horizon)
        # can initialize member variables here
        #START EDITING HERE
        self.num_arms = num_arms
        self.horizon = horizon

        self.time = 0
        self.counts = np.zeros(num_arms)
        self.rewards = np.zeros(num_arms)
        self.means = np.zeros(num_arms)
        self.ucbs = np.ones(num_arms)

        # per arm, window size and counter
        self.window = np.ones(num_arms)
        self.counter = np.zeros(num_arms)

        # parameters
        self.window_scaler = 1.1
        self.c = 3
        #END EDITING HERE
    
    def _compute_ucb(self, arm):
        p_emp_arm = self.means[arm]
        u_arm = self.counts[arm]
        # Binary search to find the optimal q, which gives us our KL-ucb
        upper_bound = (math.log(self.time) + self.c*math.log(math.log(max(2, self.time))))/u_arm
        low = p_emp_arm
        high = 1
        for _ in range(25):
            mid = (low + high)/2
            if(kl_divergence(p_emp_arm, mid) <= upper_bound):
                low = mid
            else:
                high = mid

            if (high - low) < 1e-6:
                break

        kl_ucb = 0.5*(high+low) 
        return kl_ucb
    
    def give_pull(self):
        #START EDITING HERE
        # First ensure that all arms are pulled at least once 
        for arm in range(self.num_arms):
            if self.counts[arm] == 0: 
                return arm
        
        # Once all arms are pulled at least once, pull the arm with the highest stored value of kl-ucb using number of counts as a tie-breaker
        best = max(range(self.num_arms), key=lambda a: (self.ucbs[a], -self.counts[a]))
        return best
        #END EDITING HERE
    
    def get_reward(self, arm_index, reward):
        #START EDITING HERE
        # Basic Updates
        self.counts[arm_index]+=1 
        self.rewards[arm_index]+=reward
        self.means[arm_index]=self.rewards[arm_index]/self.counts[arm_index]
        self.time+=1

        # Increment the counter for the pulled arm which keeps track of the number of pulls since last recomputation of kl-ucb
        self.counter[arm_index] += 1
        # Ensure that every arm has an initial KL-UCB by computing immediately after the first pull
        if self.counts[arm_index] == 1:
            self.ucbs[arm_index] = self._compute_ucb(arm_index)
            self.counter[arm_index] = 0
            self.window[arm_index] = 1

        # If the window is complete, we reset the counter and scale our window exponentially 
        if self.counter[arm_index] >= self.window[arm_index]:
            self.ucbs[arm_index] = self._compute_ucb(arm_index)
            new_window = math.ceil(self.window[arm_index] * self.window_scaler)
            self.window[arm_index] = new_window
            self.counter[arm_index] = 0
        #END EDITING HERE

# ------------------ Bonus KL-UCB Algorithm (Optional - 1 bonus mark) ------------------

class KL_UCB_Bonus(Algorithm):
    """
    BONUS ALGORITHM (Optional - 1 bonus mark)
    
    This algorithm must produce EXACTLY IDENTICAL regret trajectories to KL_UCB_Standard
    while achieving significant speedup. Students implementing this will earn 1 bonus mark.
    
    Requirements for bonus:
    - Must produce identical regret trajectories (checked with strict tolerance)
    - Must achieve specified speedup thresholds on bonus testcases
    - Must include detailed explanation in report
    """
    # You can define other functions also in the class if needed

    def __init__(self, num_arms, horizon):
        super().__init__(num_arms, horizon)
        # can initialize member variables here
        #START EDITING HERE
        self.time = 0
        self.counts = np.zeros(num_arms, dtype=int)
        self.successes = np.zeros(num_arms, dtype=float)
        self.c = 3.0 # parameter for KL-ucb which we set initially 
        self.last_pulled = None
        self.ucbs = np.zeros(num_arms)
        #END EDITING HERE
    
    def give_pull(self):
        #START EDITING HERE
        self.time += 1
        best_arm = None

        for arm in range(self.num_arms):
            if self.counts[arm] == 0: # First ensure that all arms are pulled at least once 
                return arm
        
        if(self.last_pulled == None): # Ensure that after the initial round we pull the best UCB arm as we would in normal UCB
            for arm in range(self.num_arms):
                p_emp_arm = self.successes[arm] / self.counts[arm]
                u_arm = self.counts[arm]
                # Binary search to find the optimal q, which gives us our KL-ucb
                upper_bound = (math.log(self.time) +self.c * math.log(max(math.log(max(self.time, 2)), 1.0000001))) / u_arm
                low =  p_emp_arm 
                high = 1.0
                for _ in range(25):
                    mid = 0.5*(low + high)
                    if(kl_divergence(p_emp_arm, mid) <= upper_bound):
                        low = mid
                    else:
                        high = mid

                    if (high - low) < 1e-6:
                        break

                kl_ucb = 0.5*(high+low) 
                self.ucbs[arm] = kl_ucb

            best_arm = int(np.argmax(self.ucbs))
            self.last_pulled = best_arm
            return best_arm
        

        arm = self.last_pulled
        p_emp_arm = self.successes[arm] / self.counts[arm]
        u_arm = self.counts[arm]
        # Binary search to find the optimal q, which gives us our KL-ucb
        upper_bound = (math.log(self.time) +self.c * math.log(max(math.log(max(self.time, 2)), 1.0000001))) / u_arm
        low =  p_emp_arm 
        high = 1.0
        for _ in range(25):
            mid = 0.5*(low + high)
            if(kl_divergence(p_emp_arm, mid) <= upper_bound):
                low = mid
            else:
                high = mid

            if (high - low) < 1e-6:
                break

        kl_ucb = 0.5*(high+low) 
        best_ucb = kl_ucb

        for arm in range(self.num_arms):
            if arm != self.last_pulled:
                p_emp_arm = self.successes[arm] / self.counts[arm]
                u_arm = self.counts[arm]
                # Binary search to find the optimal q, which gives us our KL-ucb
                upper_bound = (math.log(self.time) +self.c * math.log(max(math.log(max(self.time, 2)), 1.0000001))) / u_arm
                if kl_divergence(p_emp_arm, best_ucb) > upper_bound: #there is no chance we can beat by recomputing in this turn
                    continue
                else:
                    low =  p_emp_arm 
                    high = 1.0
                    for _ in range(25):
                        mid = 0.5*(low + high)
                        if(kl_divergence(p_emp_arm, mid) <= upper_bound):
                            low = mid
                        else:
                            high = mid

                        if (high - low) < 1e-6:
                            break

                    kl_ucb = 0.5*(high+low) 
                    self.ucbs[arm] = kl_ucb
            else:
                self.ucbs[self.last_pulled] = best_ucb

        best_arm = int(np.argmax(self.ucbs))
        self.last_pulled = best_arm
        return best_arm
        #END EDITING HERE
    
    def get_reward(self, arm_index, reward):
        #START EDITING HERE
        self.counts[arm_index] += 1
        self.successes[arm_index] += reward