
import torch

from environment.cyborg_setup import create_cyborg_environment

from mappo.actor_network import ActorNetwork
from mappo.central_critic import CentralCritic
from mappo.trainer import MAPPOTrainer
from mappo.environment_runner import CAGE4MAPPOEnvironmentRunner


# ==========================================
# SAGE-DEFENCE POLICY EVALUATION TEST
# ==========================================

OBSERVATION_SIZE = 16
NUMBER_OF_AGENTS = 5
ACTION_SIZE = 8
GLOBAL_STATE_SIZE = OBSERVATION_SIZE * NUMBER_OF_AGENTS

MAX_STEPS = 5
SEED = 42


def main():

    print("\n===================================")
    print(" SAGE-DEFENCE POLICY EVALUATION")
    print("===================================\n")

    # 1. Create five actor networks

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

    # 4. Create CAGE4 environment

    cyborg = create_cyborg_environment(
        steps=MAX_STEPS,
        seed=SEED
    )

    print("[PASS] CAGE4 environment created")

    # 5. Create environment runner

    runner = CAGE4MAPPOEnvironmentRunner(
        cyborg=cyborg,
        actors=actors,
        trainer=trainer,
        max_steps=MAX_STEPS,
        device="cpu"
    )

    print("[PASS] Environment runner created")

    # 6. Capture model parameters before evaluation

    actor_parameters_before = {
        name: [
            parameter.detach().clone()
            for parameter in actor.parameters()
        ]
        for name, actor in actors.items()
    }

    critic_parameters_before = [
        parameter.detach().clone()
        for parameter in critic.parameters()
    ]

    # 7. Run deterministic evaluation

    print("\nRunning evaluation episode...\n")

    result = runner.evaluate_episode(seed=SEED)

    # 8. Verify actor parameters did not change

    print("\n========== PARAMETER CHECK ==========")

    for name, actor in actors.items():

        changed = any(
            not torch.equal(before, after.detach())
            for before, after in zip(
                actor_parameters_before[name],
                actor.parameters()
            )
        )

        print(f"{name} parameters changed: {changed}")

        assert not changed, (
            f"{name} parameters changed during evaluation!"
        )

    # 9. Verify critic parameters did not change

    critic_changed = any(
        not torch.equal(before, after.detach())
        for before, after in zip(
            critic_parameters_before,
            critic.parameters()
        )
    )

    print("Critic parameters changed:", critic_changed)

    assert not critic_changed, (
        "Critic parameters changed during evaluation!"
    )

    # 10. Display evaluation results

    print("\n========== EVALUATION RESULTS ==========")

    print("Evaluation seed:", result["evaluation_seed"])
    print("Episode steps:", result["episode_steps"])
    print("Episode reward:", result["episode_reward"])
    print(
        "Average reward per step:",
        result["average_team_reward_per_step"]
    )
    print("Episode terminated:", result["episode_done"])
    print("Episode truncated:", result["truncated"])

    print("\nAction counts:")

    for action, count in result["action_counts"].items():
        print(f"{action}: {count}")

    # 11. Validate results

    assert result["episode_steps"] > 0
    assert result["episode_steps"] <= MAX_STEPS

    assert (
        result["episode_done"] or result["truncated"]
    ), "Evaluation episode did not terminate or truncate"

    assert sum(result["action_counts"].values()) == (
        result["episode_steps"] * NUMBER_OF_AGENTS
    ), "Action count mismatch"

    print("\n[PASS] Evaluation episode completed")
    print("[PASS] Actor parameters unchanged")
    print("[PASS] Critic parameters unchanged")
    print("[PASS] Action statistics validated")

    print("\n===================================")
    print(" POLICY EVALUATION TEST PASSED")
    print("===================================")


if __name__ == "__main__":
    main()
