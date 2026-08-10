"""
Phase 15: Exact Bellman Dynamic Programming (Value Iteration & Policy Extraction)

Implements:
1. Bellman Value Iteration: V_{k+1}(s) = max_a sum_{s'} P(s'|s,a) [R(s,a,s') + gamma * V_k(s')]
2. Action-Value Function Q*(s, a): Q*(s, a) = sum_{s'} P(s'|s,a) [R(s,a,s') + gamma * V*(s')]
3. Policy Extraction: pi*(s) = argmax_a Q*(s, a)
4. Policy Evaluation: Computes true V^pi(s) for arbitrary policies.
"""

import os
import sys
import numpy as np
from typing import Dict, List, Tuple
from grid_goat_mdp import GridGoatMDP

# Safe UTF-8 console output on Windows
if sys.stdout.encoding and sys.stdout.encoding.lower() != "utf-8":
    try:
        sys.stdout.reconfigure(encoding="utf-8")
    except Exception:
        pass


def value_iteration(
    mdp: GridGoatMDP,
    gamma: float = 0.95,
    theta: float = 1e-6,
    max_iterations: int = 1000,
) -> Tuple[np.ndarray, np.ndarray, List[float]]:
    """
    Solves for the optimal Value Function V*(s) and optimal Policy pi*(s) via Value Iteration.
    
    Returns:
        V: 1D array of shape (num_states,) containing optimal state values V*(s).
        policy: 1D array of shape (num_states,) containing optimal action indices pi*(s).
        deltas: List of maximum value changes (Delta) per iteration.
    """
    V = np.zeros(mdp.num_states, dtype=np.float64)
    deltas = []

    for it in range(max_iterations):
        delta = 0.0
        V_new = np.zeros_like(V)

        for s in range(mdp.num_states):
            if mdp.is_terminal(s):
                V_new[s] = 0.0
                continue

            # Compute Q(s, a) for all actions
            q_values = np.zeros(mdp.num_actions)
            for a in range(mdp.num_actions):
                transitions = mdp.get_transitions(s, a)
                q_sa = sum(prob * (reward + gamma * V[next_s]) for prob, next_s, reward, _ in transitions)
                q_values[a] = q_sa

            # Bellman Optimality Backup
            V_new[s] = np.max(q_values)
            delta = max(delta, abs(V_new[s] - V[s]))

        V = V_new
        deltas.append(delta)

        if delta < theta:
            break

    # Extract Optimal Policy pi*(s) = argmax_a Q*(s, a)
    policy = np.zeros(mdp.num_states, dtype=np.int32)
    for s in range(mdp.num_states):
        if mdp.is_terminal(s):
            policy[s] = 0
            continue

        q_values = np.zeros(mdp.num_actions)
        for a in range(mdp.num_actions):
            transitions = mdp.get_transitions(s, a)
            q_values[a] = sum(prob * (reward + gamma * V[next_s]) for prob, next_s, reward, _ in transitions)

        policy[s] = int(np.argmax(q_values))

    return V, policy, deltas


def evaluate_policy(
    mdp: GridGoatMDP,
    policy: np.ndarray,
    gamma: float = 0.95,
    theta: float = 1e-6,
) -> np.ndarray:
    """
    Computes the true State-Value Function V^pi(s) for a given fixed policy.
    """
    V = np.zeros(mdp.num_states, dtype=np.float64)

    while True:
        delta = 0.0
        V_new = np.zeros_like(V)

        for s in range(mdp.num_states):
            if mdp.is_terminal(s):
                V_new[s] = 0.0
                continue

            a = policy[s]
            transitions = mdp.get_transitions(s, a)
            V_new[s] = sum(prob * (reward + gamma * V[next_s]) for prob, next_s, reward, _ in transitions)
            delta = max(delta, abs(V_new[s] - V[s]))

        V = V_new
        if delta < theta:
            break

    return V


def print_value_grid(mdp: GridGoatMDP, V: np.ndarray, title: str = "State Values V(s)"):
    """Prints a clean ASCII grid of state values."""
    print(f"\n--- {title} ---")
    grid = V.reshape((mdp.rows, mdp.cols))
    for r in range(mdp.rows):
        row_str = " | ".join(f"{grid[r, c]:+6.2f}" for c in range(mdp.cols))
        print(f"Row {r}: [ {row_str} ]")


def print_policy_grid(mdp: GridGoatMDP, policy: np.ndarray, title: str = "Optimal Policy pi*(s)"):
    """Prints a clean ASCII grid of policy action symbols."""
    print(f"\n--- {title} ---")
    for r in range(mdp.rows):
        row_symbols = []
        for c in range(mdp.cols):
            pos = (r, c)
            s = mdp.pos_to_state(pos)
            if pos == mdp.grass_pos:
                row_symbols.append("🌿 G")
            elif pos == mdp.tiger_pos:
                row_symbols.append("🐅 T")
            elif mdp.is_obstacle(pos):
                row_symbols.append("🧱 X")
            else:
                row_symbols.append(f" {GridGoatMDP.ACTION_SYMBOLS[policy[s]]}  ")
        print(f"Row {r}: [ " + " | ".join(row_symbols) + " ]")


def main():
    print("=" * 80)
    print("PHASE 15: EXACT BELLMAN VALUE ITERATION & POLICY EXTRACTION")
    print("=" * 80)

    mdp = GridGoatMDP()
    gamma = 0.95

    V_opt, policy_opt, deltas = value_iteration(mdp, gamma=gamma, theta=1e-6)
    print(f"Value Iteration converged in {len(deltas)} iterations (Final Delta: {deltas[-1]:.2e})!")

    print_value_grid(mdp, V_opt, title=f"Optimal State Values V*(s) [gamma={gamma}]")
    print_policy_grid(mdp, policy_opt, title=f"Optimal Policy pi*(s) Decisions")

    # Evaluate Random Policy Baseline
    random_policy = np.random.randint(0, 4, size=mdp.num_states)
    V_random = evaluate_policy(mdp, random_policy, gamma=gamma)
    
    s_start = mdp.pos_to_state((0, 0))
    print("\n" + "=" * 80)
    print("STARTING TILE (0,0) PERFORMANCE COMPARISON:")
    print(f"  Random Policy Value V_rand(0,0):    {V_random[s_start]:+6.2f}")
    print(f"  Optimal Policy Value V*(0,0):       {V_opt[s_start]:+6.2f} (Superior by {V_opt[s_start] - V_random[s_start]:+.2f} points!)")
    print("=" * 80)


if __name__ == "__main__":
    main()
