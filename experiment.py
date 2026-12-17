import numpy as np

from epsilon_greedy import run_once
from metrics import cumulative_pseudo_regret
from ucb1 import run_ucb1
from thompson_sampling import run_thompson_sampling

def epsilon_greedy_wrapper(probabilities, T, seed):
    return run_once(probabilities, 0.1, T, seed)

def ucb1_wrapper(probabilities, T, seed):
    actions, _, _, _ = run_ucb1(probabilities, T, seed)
    return cumulative_pseudo_regret(actions, probabilities)

def thompson_sampling(probabilities, T, seed):
    actions, _, _, _ = run_thompson_sampling(probabilities, T, seed)
    return cumulative_pseudo_regret(actions, probabilities)

algorithms = {
    "epsilon-greedy": epsilon_greedy_wrapper,
    'UCB1': ucb1_wrapper,
    "Thompson Sampling": thompson_sampling,
}

def run_experiment(algorithm, probabilities, T, seeds):
    curves = []
    for seed in seeds:
        cumulative_regret = algorithm(probabilities, T, seed)
        curves.append(cumulative_regret)
    curves = np.array(curves)
    return np.mean(curves, axis=0)
