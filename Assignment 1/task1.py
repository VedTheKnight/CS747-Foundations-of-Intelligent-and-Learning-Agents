"""
NOTE: You are only allowed to edit this file between the lines that say:
    # START EDITING HERE
    # END EDITING HERE

This file contains the base Algorithm class that all algorithms should inherit
from. Here are the method details:
    - __init__(self, num_arms, horizon): This method is called when the class
        is instantiated. Here, you can add any other member variables that you
        need in your algorithm.
    
    - give_pull(self): This method is called when the algorithm needs to
        select an arm to pull. The method should return the index of the arm
        that it wants to pull (0-indexed).
    
    - get_reward(self, arm_index, reward): This method is called just after the 
        give_pull method. The method should update the algorithm's internal
        state based on the arm that was pulled and the reward that was received.
        (The value of arm_index is the same as the one returned by give_pull.)

We have implemented the epsilon-greedy algorithm for you. You can use it as a
reference for implementing your own algorithms.
"""

import numpy as np
import math
# Hint: math.log is much faster than np.log for scalars

class Algorithm:
    def __init__(self, num_arms, horizon):
        self.num_arms = num_arms
        self.horizon = horizon
    
    def give_pull(self):
        raise NotImplementedError
    
    def get_reward(self, arm_index, reward):
        raise NotImplementedError

# Example implementation of Epsilon Greedy algorithm
class Eps_Greedy(Algorithm):
    def __init__(self, num_arms, horizon):
        super().__init__(num_arms, horizon)
        # Extra member variables to keep track of the state
        self.eps = 0.1
        self.counts = np.zeros(num_arms)
        self.values = np.zeros(num_arms)
    
    def give_pull(self):
        if np.random.random() < self.eps:
            return np.random.randint(self.num_arms)
        else:
            return np.argmax(self.values)
    
    def get_reward(self, arm_index, reward):
        self.counts[arm_index] += 1
        n = self.counts[arm_index]
        value = self.values[arm_index]
        new_value = ((n - 1) / n) * value + (1 / n) * reward
        self.values[arm_index] = new_value


# START EDITING HERE
# You can use this space to define any helper functions that you need
def kl_divergence(p, q):
    eps = 1e-12
    p = min(max(p, eps), 1 - eps)
    q = min(max(q, eps), 1 - eps)
    return p * math.log(p / q) + (1 - p) * math.log((1 - p) / (1 - q))

# END EDITING HERE

class UCB(Algorithm):
    def __init__(self, num_arms, horizon):
        super().__init__(num_arms, horizon)
        # You can add any other variables you need here
        # START EDITING HERE
        self.time = 0
        self.counts = np.zeros(num_arms)
        self.values = np.zeros(num_arms)
        # END EDITING HERE
    
    def give_pull(self):
        # START EDITING HERE
        self.time += 1
        best_arm = None
        best_ucb = -1
        for arm in range(self.num_arms):
            if self.counts[arm] == 0: # First ensure that all arms are pulled at least once 
                return arm
            else:
                ucb = self.values[arm] + math.sqrt((2*math.log(self.time))/self.counts[arm])
                if ucb > best_ucb:
                    best_ucb = ucb
                    best_arm = arm
        return best_arm
        # END EDITING HERE  
        
    
    def get_reward(self, arm_index, reward):
        # START EDITING HERE
        self.counts[arm_index] += 1
        n = self.counts[arm_index]
        value = self.values[arm_index]
        new_value = ((n - 1) / n) * value + (1 / n) * reward
        self.values[arm_index] = new_value
        # END EDITING HERE


class KL_UCB(Algorithm):
    def __init__(self, num_arms, horizon):
        super().__init__(num_arms, horizon)
        # You can add any other variables you need here
        # START EDITING HERE
        self.time = 0
        self.counts = np.zeros(num_arms)
        self.values = np.zeros(num_arms)
        self.c = 3 # parameter for KL-ucb which we set initially 
        # END EDITING HERE
    
    def give_pull(self):
        # START EDITING HERE
        self.time += 1
        best_arm = None
        best_ucb = -1 

        for arm in range(self.num_arms):
            if self.counts[arm] == 0: # First ensure that all arms are pulled at least once 
                return arm
        
        for arm in range(self.num_arms):
            p_emp_arm = self.values[arm]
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
            if kl_ucb > best_ucb: 
                best_ucb = kl_ucb
                best_arm = arm

        return best_arm
        # END EDITING HERE
    
    def get_reward(self, arm_index, reward):
        # START EDITING HERE
        self.counts[arm_index] += 1
        n = self.counts[arm_index]
        value = self.values[arm_index]
        new_value = ((n - 1) / n) * value + (1 / n) * reward
        self.values[arm_index] = new_value
        # END EDITING HERE

class Thompson_Sampling(Algorithm):
    def __init__(self, num_arms, horizon):
        super().__init__(num_arms, horizon)
        # You can add any other variables you need here
        # START EDITING HERE
        self.s_a = np.ones(num_arms) # stores number_of_successes + 1
        self.f_a = np.ones(num_arms) # stores number_of_failures + 1
        # END EDITING HERE
    
    def give_pull(self):
        # START EDITING HERE
        # Sample from Beta distribution for each arm
        x_a = np.random.beta(self.s_a, self.f_a)
        return np.argmax(x_a)
        # END EDITING HERE
    
    def get_reward(self, arm_index, reward):
        # START EDITING HERE
        if(reward == 1):
            self.s_a[arm_index] += 1
        else:
            self.f_a[arm_index] += 1
        # END EDITING HERE
