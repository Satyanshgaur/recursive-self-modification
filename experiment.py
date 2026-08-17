"""
Recursive Self-Improvement Experiment

Question:
    Does recursive self-improvement continue to benefit from
    increasing computational resources?

This is inspired by the recursive self-modification idea behind
Gödel Machines / Gödel Agents / Darwin Gödel Machine, but is
intentionally a focused benchmark experiment rather than a full
implementation of those complex systems.
"""

import copy
import math
import os
import random
from dataclasses import dataclass

import matplotlib.pyplot as plt


# ============================================================
# 1. THE ENVIRONMENT
# ============================================================

TARGET = 7.0


def environment(x):
    """
    Reward function.

    Maximum reward = 0.0 when x == TARGET (7.0).
    Worse solutions receive increasingly negative rewards.
    """
    return -(x - TARGET) ** 2


# ============================================================
# 2. THE AGENT'S SELF-MODIFIABLE ALGORITHM
# ============================================================

@dataclass
class Strategy:
    """
    This is the part of the agent that it can modify.

    Notice that the agent isn't directly modifying x.
    It is modifying the algorithm used to search for x.
    """

    step_size: float = 1.0
    exploration: float = 0.5
    candidates: int = 10

    # Meta-hyperparameters:
    # These control how the agent modifies itself.
    step_mutation_probability: float = 0.33
    exploration_mutation_probability: float = 0.33
    candidate_mutation_probability: float = 0.34


# ============================================================
# 3. SEARCH USING THE CURRENT SELF
# ============================================================

def solve(strategy, compute_budget):
    """
    Use the current strategy to search for the best x.

    compute_budget represents the amount of computation available
    to the agent (number of function evaluations).

    More candidates / evaluations = more computation.
    """
    best_x = 0.0
    best_reward = environment(best_x)

    evaluations = 0

    while evaluations < compute_budget:
        # Generate candidate solutions using the current strategy.
        for _ in range(strategy.candidates):
            if evaluations >= compute_budget:
                break

            # Exploration (global random jump):
            if random.random() < strategy.exploration:
                x = random.uniform(-20, 20)
            # Exploitation (local Gaussian search around best found x):
            else:
                x = best_x + random.gauss(0, strategy.step_size)

            reward = environment(x)
            evaluations += 1

            if reward > best_reward:
                best_x = x
                best_reward = reward

    return best_x, best_reward


# ============================================================
# 4. SELF-MODIFICATION & META-SELF-MODIFICATION
# ============================================================

def mutate(strategy):
    """
    The agent proposes a modification to its own algorithm.

    Importantly, we modify the STRATEGY rather than directly
    modifying the solution.
    """
    child = copy.deepcopy(strategy)
    r = random.random()

    if r < strategy.step_mutation_probability:
        # Modify how aggressively the agent searches locally.
        multiplier = random.choice([0.5, 0.75, 1.25, 1.5, 2.0])
        child.step_size *= multiplier
        child.step_size = max(0.01, min(child.step_size, 20.0))

    elif r < (
        strategy.step_mutation_probability
        + strategy.exploration_mutation_probability
    ):
        # Modify exploration/exploitation tradeoff.
        child.exploration += random.uniform(-0.15, 0.15)
        child.exploration = max(0.0, min(child.exploration, 1.0))

    else:
        # Modify computational batch allocation.
        child.candidates += random.choice([-3, -2, 2, 3, 5])
        child.candidates = max(1, min(child.candidates, 100))

    # --------------------------------------------------------
    # Meta-self-modification:
    # Occasionally (10% chance) the agent changes how it changes itself.
    # --------------------------------------------------------
    if random.random() < 0.10:
        probs = [
            child.step_mutation_probability,
            child.exploration_mutation_probability,
            child.candidate_mutation_probability,
        ]

        index = random.randrange(3)
        probs[index] += random.uniform(-0.1, 0.1)
        probs = [max(0.05, min(p, 0.9)) for p in probs]
        total = sum(probs)
        probs = [p / total for p in probs]

        (
            child.step_mutation_probability,
            child.exploration_mutation_probability,
            child.candidate_mutation_probability,
        ) = probs

    return child


# ============================================================
# 5. ONE RECURSIVE SELF-IMPROVEMENT RUN
# ============================================================

def run_agent(compute_budget, generations=100, seed=None):
    """
    Run one self-improvement trajectory.

    Each generation:
        1. Evaluate current agent
        2. Modify its own strategy
        3. Evaluate modified agent
        4. Keep the modification if it improves performance
    """
    if seed is not None:
        random.seed(seed)

    strategy = Strategy()
    history = []

    for generation in range(generations):
        # Evaluate current self.
        _, current_reward = solve(strategy, compute_budget)

        # Propose a modification to itself.
        candidate_strategy = mutate(strategy)

        # Evaluate the modified self.
        _, candidate_reward = solve(candidate_strategy, compute_budget)

        # Self-improvement rule:
        # Keep the modification only if it makes the agent better.
        if candidate_reward > current_reward:
            strategy = candidate_strategy
            current_reward = candidate_reward

        history.append(current_reward)

    return history, strategy


# ============================================================
# 6. RUN THE ACTUAL EXPERIMENT
# ============================================================

def experiment(budgets=None, generations=100, runs_per_budget=20):
    """
    Run the self-improvement experiment across multiple compute budgets.
    """
    if budgets is None:
        budgets = [100, 500, 2_000, 10_000]

    results = {}

    for budget in budgets:
        print(f"Running budget = {budget:,} ({runs_per_budget} runs x {generations} generations)...")
        all_runs = []

        for run in range(runs_per_budget):
            history, final_strategy = run_agent(
                compute_budget=budget,
                generations=generations,
                seed=run,
            )
            all_runs.append(history)

        results[budget] = all_runs

    return results


# ============================================================
# 7. ANALYZE RESULTS
# ============================================================

def summarize(results):
    """
    Print summary statistics of the final generation rewards across budgets.
    """
    print("\n" + "=" * 46)
    print("           FINAL PERFORMANCE SUMMARY          ")
    print("=" * 46)
    print(f"{'Budget':<12}{'Mean Reward':>16}{'Std Dev':>16}")
    print("-" * 46)

    summary_data = []

    for budget, runs in results.items():
        final_scores = [run[-1] for run in runs]
        mean = sum(final_scores) / len(final_scores)
        variance = sum((x - mean) ** 2 for x in final_scores) / len(final_scores)
        std = math.sqrt(variance)

        print(f"{budget:<12,}{mean:>16.6f}{std:>16.6f}")
        summary_data.append((budget, mean, std))

    print("=" * 46 + "\n")
    return summary_data


# ============================================================
# 8. PLOT SELF-IMPROVEMENT
# ============================================================

def plot_results(results, output_path="results.png", show_plot=False):
    """
    Plot mean reward trajectories and log error for each compute budget over generations.
    Saves the figure to output_path.
    """
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(15, 6), dpi=150)

    palette = ["#e74c3c", "#f39c12", "#3498db", "#2ecc71"]

    for i, (budget, runs) in enumerate(results.items()):
        generations = len(runs[0])
        means = []
        log_errors = []

        for generation in range(generations):
            values = [run[generation] for run in runs]
            mean_val = sum(values) / len(values)
            means.append(mean_val)
            # Distance / error metric: sqrt(-reward) = |x - 7.0|
            errors = [math.sqrt(max(0.0, -v)) for v in values]
            mean_err = sum(errors) / len(errors)
            log_errors.append(max(mean_err, 1e-6))

        color = palette[i % len(palette)]
        
        # Panel 1: Performance / Reward (Linear)
        ax1.plot(
            range(generations),
            means,
            label=f"Compute Budget = {budget:,}",
            color=color,
            linewidth=2.0,
        )

        # Panel 2: Optimality Gap |x - 7.0| (Log Scale)
        ax2.plot(
            range(generations),
            log_errors,
            label=f"Compute Budget = {budget:,}",
            color=color,
            linewidth=2.0,
        )

    ax1.set_xlabel("Self-Modification Generation", fontsize=11, fontweight="bold")
    ax1.set_ylabel("Reward: $-(x - 7.0)^2$ (Higher is better)", fontsize=11, fontweight="bold")
    ax1.set_title("Performance / Reward Trajectory", fontsize=12, fontweight="bold", pad=10)
    ax1.legend(frameon=True, facecolor="white", edgecolor="#cccccc", fontsize=10)
    ax1.grid(True, linestyle="--", alpha=0.5)

    ax2.set_yscale("log")
    ax2.set_xlabel("Self-Modification Generation", fontsize=11, fontweight="bold")
    ax2.set_ylabel("Optimality Gap: $|x - 7.0|$ (Log Scale, Lower is better)", fontsize=11, fontweight="bold")
    ax2.set_title("Optimality Gap Scaling (Log Scale)", fontsize=12, fontweight="bold", pad=10)
    ax2.legend(frameon=True, facecolor="white", edgecolor="#cccccc", fontsize=10)
    ax2.grid(True, linestyle="--", alpha=0.5, which="both")

    plt.suptitle("Recursive Self-Improvement Under Different Compute Budgets", fontsize=14, fontweight="bold", y=0.98)
    plt.tight_layout()

    plt.savefig(output_path, dpi=150)
    print(f"Plot saved to: {output_path}")

    if show_plot:
        try:
            plt.show()
        except Exception:
            pass


# ============================================================
# MAIN
# ============================================================

if __name__ == "__main__":
    results = experiment()
    summarize(results)
    plot_results(results, output_path="results.png")
