
from mappo.actor_network import ActorNetwork
from mappo.central_critic import CentralCritic
from mappo.trainer import MAPPOTrainer
from mappo.policy_evaluator import PolicyEvaluator


# ==========================================
# SAGE-DEFENCE MULTI-EPISODE EVALUATION
# ==========================================

OBSERVATION_SIZE = 16
NUMBER_OF_AGENTS = 5
ACTION_SIZE = 8

GLOBAL_STATE_SIZE = (
    OBSERVATION_SIZE * NUMBER_OF_AGENTS
)

MAX_STEPS = 5

EVALUATION_SEEDS = [
    100, 101, 102, 103, 104
]


def main():

    print("\n========================================")
    print(" SAGE-DEFENCE MULTI-EPISODE EVALUATION")
    print("========================================\n")

    # 1. Create five actors

    actors = {
        f"blue_agent_{i}": ActorNetwork(
            observation_size=OBSERVATION_SIZE,
            action_size=ACTION_SIZE
        )
        for i in range(NUMBER_OF_AGENTS)
    }

    print("[PASS] Five actors created")

    # 2. Create central critic

    critic = CentralCritic(
        state_size=GLOBAL_STATE_SIZE
    )

    print("[PASS] Central critic created")

    # 3. Create MAPPO trainer

    trainer = MAPPOTrainer(
        actors=actors,
        critic=critic,
        epochs=2
    )

    print("[PASS] MAPPO trainer created")

    # 4. Create policy evaluator

    evaluator = PolicyEvaluator(
        actors=actors,
        trainer=trainer,
        max_steps=MAX_STEPS,
        device="cpu"
    )

    print("[PASS] Policy evaluator created")

    # 5. Run multi-episode evaluation

    print("\nStarting five evaluation episodes...")

    evaluation_results = evaluator.evaluate(
        seeds=EVALUATION_SEEDS
    )

    statistics = evaluation_results["statistics"]
    episodes = evaluation_results["episodes"]

    # 6. Display individual episode results

    print("\n========== INDIVIDUAL EPISODES ==========")

    for index, episode in enumerate(episodes, start=1):

        print(f"\nEpisode {index}")

        print("Seed:", episode["evaluation_seed"])

        print("Reward:", episode["episode_reward"])

        print("Steps:", episode["episode_steps"])

        print("Terminated:", episode["episode_done"])

        print("Truncated:", episode["truncated"])

    # 7. Display aggregate statistics

    print("\n========== AGGREGATE STATISTICS ==========")

    print(
        "Number of episodes:",
        statistics["number_of_episodes"]
    )

    print(
        "Mean episode reward:",
        statistics["mean_episode_reward"]
    )

    print(
        "Reward standard deviation:",
        statistics["std_episode_reward"]
    )

    print(
        "Mean reward per step:",
        statistics["mean_reward_per_step"]
    )

    print(
        "Mean episode length:",
        statistics["mean_episode_length"]
    )

    print(
        "Episode length standard deviation:",
        statistics["std_episode_length"]
    )

    print(
        "Termination rate:",
        statistics["termination_rate"]
    )

    print(
        "Truncation rate:",
        statistics["truncation_rate"]
    )

    # 8. Display combined action distribution

    print("\n========== ACTION TOTALS ==========")

    for action, count in statistics["action_totals"].items():

        print(f"{action}: {count}")

    # 9. Validate results

    assert len(episodes) == len(EVALUATION_SEEDS)

    assert statistics["number_of_episodes"] == 5

    assert all(
        episode["episode_steps"] > 0
        and episode["episode_steps"] <= MAX_STEPS
        for episode in episodes
    )

    assert statistics["model_parameters_unchanged"] is True

    assert sum(
        statistics["action_totals"].values()
    ) == sum(
        episode["episode_steps"] * NUMBER_OF_AGENTS
        for episode in episodes
    )

    print("\n========== VALIDATION ==========")

    print("[PASS] Five evaluation episodes completed")

    print("[PASS] Aggregate statistics calculated")

    print("[PASS] Action totals validated")

    print("[PASS] Actor and critic parameters unchanged")

    print("\n========================================")
    print(" MULTI-EPISODE EVALUATION PASSED")
    print("========================================")


if __name__ == "__main__":
    main()
