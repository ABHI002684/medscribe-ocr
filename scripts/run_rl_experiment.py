
import json
import random
from pathlib import Path

import pandas as pd

from medscribe.rl.environment import OCREnvironment, ACTIONS
from medscribe.rl.policy import QLearningPolicy


ROOT = Path(__file__).resolve().parents[1]

PREDICTIONS = ROOT / "outputs/predictions/validation_predictions.csv"
GROUND_TRUTH = ROOT / "data/processed/validation.csv"
LEXICON = ROOT / "data/processed/lexicon.txt"
OUTPUT_DIR = ROOT / "experiments/rl_experiments"

EPISODES = 20
SEED = 42
REVIEW_COST = 0.75


def create_environment():
    return OCREnvironment(
        predictions_path=PREDICTIONS,
        ground_truth_path=GROUND_TRUTH,
        lexicon_path=LEXICON,
        correction_threshold=0.75,
        review_cost=REVIEW_COST,
    )


def run_episode(env, policy=None, fixed_action=None, training=False):
    state = env.reset()

    total_reward = 0.0
    correct = 0
    reviewed = 0
    action_counts = {action: 0 for action in ACTIONS}
    records = []

    while state is not None:
        if fixed_action is not None:
            action = fixed_action
        else:
            action = policy.choose_action(state, training=training)

        next_state, reward, done, info = env.step(action)

        if training:
            policy.update(
                state,
                action,
                reward,
                next_state,
                done,
            )

        total_reward += reward
        correct += int(info["correct"])
        reviewed += int(info["reviewed"])
        action_counts[action] += 1

        if not training:
            records.append({
                "action": action,
                "prediction": info["prediction"],
                "candidate": info["candidate"],
                "ground_truth": info["ground_truth"],
                "output": info["output"],
                "correct": info["correct"],
                "reward": reward,
            })

        state = next_state

    count = len(env)

    return {
        "reward": total_reward,
        "accuracy": correct / count,
        "review_rate": reviewed / count,
        "action_counts": action_counts,
        "records": records,
    }


def main():
    random.seed(SEED)
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    policy = QLearningPolicy(
        learning_rate=0.1,
        discount_factor=0.0,
        epsilon=1.0,
        epsilon_decay=0.90,
        min_epsilon=0.05,
        seed=SEED,
    )

    print("Training Q-learning policy...")

    training_history = []

    for episode in range(1, EPISODES + 1):
        env = create_environment()

        result = run_episode(
            env,
            policy=policy,
            training=True,
        )

        policy.decay_epsilon()

        training_history.append({
            "episode": episode,
            "reward": result["reward"],
            "accuracy": result["accuracy"],
            "review_rate": result["review_rate"],
            "epsilon": policy.epsilon,
        })

        print(
            f"Episode {episode:02d}/{EPISODES} | "
            f"Reward: {result['reward']:.2f} | "
            f"Accuracy: {result['accuracy']:.4f} | "
            f"Review: {result['review_rate']:.2%} | "
            f"Epsilon: {policy.epsilon:.3f}"
        )

    pd.DataFrame(training_history).to_csv(
        OUTPUT_DIR / "training_history.csv",
        index=False,
    )

    print("\nEvaluating learned policy...")

    results = {}

    for action in ACTIONS:
        env = create_environment()
        results[f"always_{action}"] = run_episode(
            env,
            fixed_action=action,
        )

    env = create_environment()
    results["learned_policy"] = run_episode(
        env,
        policy=policy,
        training=False,
    )

    summary = []

    for name, result in results.items():
        summary.append({
            "strategy": name,
            "reward": result["reward"],
            "accuracy": result["accuracy"],
            "review_rate": result["review_rate"],
            **{
                f"{action}_count": result["action_counts"][action]
                for action in ACTIONS
            },
        })

    summary_df = pd.DataFrame(summary)
    summary_df.to_csv(
        OUTPUT_DIR / "strategy_comparison.csv",
        index=False,
    )

    learned_records = pd.DataFrame(
        results["learned_policy"]["records"]
    )
    learned_records.to_csv(
        OUTPUT_DIR / "learned_policy_predictions.csv",
        index=False,
    )

    q_table = {
        str(state): values
        for state, values in policy.q_table.items()
    }

    with (OUTPUT_DIR / "q_table.json").open(
        "w", encoding="utf-8"
    ) as file:
        json.dump(q_table, file, indent=2)

    print("\nStrategy comparison:")
    print(summary_df.to_string(index=False))

    print(f"\nResults saved to: {OUTPUT_DIR}")


if __name__ == "__main__":
    main()
