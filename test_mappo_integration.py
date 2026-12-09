
import torch

from environment.cyborg_setup import create_cyborg_environment

from mappo.actor_network import ActorNetwork
from mappo.central_critic import CentralCritic
from mappo.trainer import MAPPOTrainer
from mappo.environment_runner import CAGE4MAPPOEnvironmentRunner


# ==========================================
# SAGE-DEFENCE MAPPO CONFIGURATION
# ==========================================

OBSERVATION_SIZE = 16
NUMBER_OF_AGENTS = 5
ACTION_SIZE = 8
GLOBAL_STATE_SIZE = OBSERVATION_SIZE * NUMBER_OF_AGENTS

MAX_STEPS = 5
SEED = 42


def main():

    print("\n===================================")
    print(" SAGE-DEFENCE MAPPO INTEGRATION TEST")
    print("===================================\n")

    # ==========================================
    # 1. CREATE FIVE ACTOR NETWORKS
    # ==========================================

    actors = {
        f"blue_agent_{i}": ActorNetwork(
            observation_size=OBSERVATION_SIZE,
            action_size=ACTION_SIZE
        )
        for i in range(NUMBER_OF_AGENTS)
    }

    print("[PASS] Five Actor networks created")

    # ==========================================
    # 2. CREATE CENTRAL CRITIC
    # ==========================================

    critic = CentralCritic(
        state_size=GLOBAL_STATE_SIZE
    )

    print("[PASS] Central Critic created")

    # ==========================================
    # 3. CREATE MAPPO TRAINER
    # ==========================================

    trainer = MAPPOTrainer(
        actors=actors,
        critic=critic,
        epochs=2,
        device="cpu"
    )

    print("[PASS] MAPPO Trainer created")

    # ==========================================
    # 4. CREATE CAGE4 ENVIRONMENT
    # ==========================================

    cyborg = create_cyborg_environment(
        steps=MAX_STEPS,
        seed=SEED
    )

    print("[PASS] CAGE4 environment created")

    # ==========================================
    # 5. CREATE ENVIRONMENT RUNNER
    # ==========================================

    runner = CAGE4MAPPOEnvironmentRunner(
        cyborg=cyborg,
        actors=actors,
        trainer=trainer,
        max_steps=MAX_STEPS,
        device="cpu"
    )

    print("[PASS] MAPPO environment runner created")

    # ==========================================
    # 6. CAPTURE PARAMETERS BEFORE TRAINING
    # ==========================================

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

    # ==========================================
    # 7. RUN MAPPO TRAINING EPISODE
    # ==========================================

    print("\nRunning MAPPO episode...\n")

    result = runner.run_episode(seed=SEED)

    # ==========================================
    # 8. VERIFY ACTOR PARAMETER UPDATES
    # ==========================================

    print("\n========== PARAMETER UPDATE CHECK ==========")

    for name, actor in actors.items():

        changed = any(
            not torch.equal(before, after.detach())
            for before, after in zip(
                actor_parameters_before[name],
                actor.parameters()
            )
        )

        print(f"{name} parameters changed: {changed}")

        assert changed, f"{name} was not updated!"

    # ==========================================
    # 9. VERIFY CRITIC PARAMETER UPDATE
    # ==========================================

    critic_changed = any(
        not torch.equal(before, after.detach())
        for before, after in zip(
            critic_parameters_before,
            critic.parameters()
        )
    )

    print("Critic parameters changed:", critic_changed)

    assert critic_changed, "Critic was not updated!"

    # ==========================================
    # 10. DISPLAY EPISODE RESULTS
    # ==========================================

    print("\n========== RESULTS ==========")

    print("Episode steps:", result["episode_steps"])
    print("Episode reward:", result["episode_reward"])
    print("Episode terminated:", result["episode_done"])
    print("Episode truncated:", result["truncated"])

    print("\nTraining metrics:")
    print(result["training_metrics"])

    # ==========================================
    # 11. BASIC VALIDATION
    # ==========================================

    assert result["episode_steps"] > 0

    assert result["episode_steps"] <= MAX_STEPS

    assert (
        result["episode_done"] or result["truncated"]
    ), "Episode did not terminate or truncate"

    print("\n[PASS] Episode completed")
    print("[PASS] All five actors updated")
    print("[PASS] Central critic updated")

    print("\n===================================")
    print(" MAPPO INTEGRATION TEST COMPLETED")
    print("===================================")


if __name__ == "__main__":
    main()

