
from mappo.actor_network import ActorNetwork
from mappo.central_critic import CentralCritic
from mappo.trainer import MAPPOTrainer
from mappo.candidate_policy_evaluator import (
    CandidatePolicyEvaluator
)


# ==========================================
# SAGE-DEFENCE CANDIDATE POLICY EVALUATION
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


def create_trainer():

    actors = {
        f"blue_agent_{i}": ActorNetwork(
            observation_size=OBSERVATION_SIZE,
            action_size=ACTION_SIZE
        )
        for i in range(NUMBER_OF_AGENTS)
    }

    critic = CentralCritic(
        state_size=GLOBAL_STATE_SIZE
    )

    return MAPPOTrainer(
        actors=actors,
        critic=critic,
        epochs=2
    )


def main():

    print("\n==========================================")
    print(" SAGE-DEFENCE CANDIDATE POLICY EVALUATION")
    print("==========================================\n")

    # 1. Create independent trainers

    active_trainer = create_trainer()

    candidate_trainer = create_trainer()

    print("[PASS] Active trainer created")
    print("[PASS] Candidate trainer created")

    # 2. Verify independent actor parameters

    for agent_name in active_trainer.actors:

        active_parameters = list(
            active_trainer.actors[agent_name].parameters()
        )

        candidate_parameters = list(
            candidate_trainer.actors[agent_name].parameters()
        )

        for active_param, candidate_param in zip(
            active_parameters,
            candidate_parameters
        ):

            assert (
                active_param.data_ptr()
                != candidate_param.data_ptr()
            ), "Active and candidate share actor parameters"

    print("[PASS] Active and candidate actors are independent")

    # 3. Create candidate evaluator

    evaluator = CandidatePolicyEvaluator(
        max_steps=MAX_STEPS,
        device="cpu"
    )

    print("[PASS] Candidate evaluator created")

    # 4. Evaluate both policies

    print("\nStarting paired policy evaluation...")

    results = evaluator.compare(
        active_trainer=active_trainer,
        candidate_trainer=candidate_trainer,
        seeds=EVALUATION_SEEDS
    )

    # 5. Extract comparison results

    active_stats = results["active_policy"]

    candidate_stats = results["candidate_policy"]

    comparison = results["comparison"]

    integrity = results["integrity"]

    # 6. Display active policy results

    print("\n========== ACTIVE POLICY ==========")

    print(
        "Mean reward:",
        active_stats["mean_episode_reward"]
    )

    print(
        "Reward standard deviation:",
        active_stats["std_episode_reward"]
    )

    print(
        "Mean reward per step:",
        active_stats["mean_reward_per_step"]
    )

    # 7. Display candidate policy results

    print("\n========== CANDIDATE POLICY ==========")

    print(
        "Mean reward:",
        candidate_stats["mean_episode_reward"]
    )

    print(
        "Reward standard deviation:",
        candidate_stats["std_episode_reward"]
    )

    print(
        "Mean reward per step:",
        candidate_stats["mean_reward_per_step"]
    )

    # 8. Display paired comparison

    print("\n========== POLICY COMPARISON ==========")

    print(
        "Mean reward improvement:",
        comparison["mean_reward_improvement"]
    )

    print(
        "Reward improvement standard deviation:",
        comparison["std_reward_improvement"]
    )

    print(
        "Candidate mean reward better:",
        comparison["candidate_mean_reward_better"]
    )

    print("\nPer-seed reward differences:")

    for seed, difference in zip(
        EVALUATION_SEEDS,
        comparison["paired_seed_differences"]
    ):

        print(f"Seed {seed}: {difference:.3f}")

    # 9. Verify model integrity

    print("\n========== MODEL INTEGRITY ==========")

    print(
        "Active parameters unchanged:",
        integrity["active_parameters_unchanged"]
    )

    print(
        "Candidate parameters unchanged:",
        integrity["candidate_parameters_unchanged"]
    )

    # 10. Validate results

    assert (
        active_stats["number_of_episodes"]
        == len(EVALUATION_SEEDS)
    )

    assert (
        candidate_stats["number_of_episodes"]
        == len(EVALUATION_SEEDS)
    )

    assert (
        active_stats["evaluation_seeds"]
        == candidate_stats["evaluation_seeds"]
        == EVALUATION_SEEDS
    )

    assert len(
        comparison["paired_seed_differences"]
    ) == len(EVALUATION_SEEDS)

    assert integrity["active_parameters_unchanged"] is True

    assert integrity["candidate_parameters_unchanged"] is True

    print("\n[PASS] Both policies evaluated")
    print("[PASS] Identical evaluation seeds verified")
    print("[PASS] Paired reward differences calculated")
    print("[PASS] Active parameters unchanged")
    print("[PASS] Candidate parameters unchanged")

    print("\n==========================================")
    print(" CANDIDATE POLICY EVALUATION PASSED")
    print("==========================================")


if __name__ == "__main__":
    main()
