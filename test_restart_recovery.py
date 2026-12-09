
import copy
import tempfile
import torch

from mappo.actor_network import ActorNetwork
from mappo.central_critic import CentralCritic
from mappo.trainer import MAPPOTrainer

from continual_learning.continual_learning_manager import (
    ContinualLearningManager
)

from continual_learning.policy_version_manager import (
    PolicyVersionManager
)

from continual_learning.candidate_adaptation_controller import (
    CandidateAdaptationController
)


AGENT_NAMES = [
    "blue_agent_0",
    "blue_agent_1",
    "blue_agent_2",
    "blue_agent_3",
    "blue_agent_4",
]


def create_trainer():
    actors = {
        name: ActorNetwork(
            observation_size=16,
            action_size=8
        )
        for name in AGENT_NAMES
    }

    critic = CentralCritic(state_size=80)

    return MAPPOTrainer(
        actors=actors,
        critic=critic,
        epochs=2
    )


def equal(first, second):

    if isinstance(first, torch.Tensor):
        return (
            isinstance(second, torch.Tensor)
            and torch.equal(first, second)
        )

    if isinstance(first, dict):
        return (
            isinstance(second, dict)
            and first.keys() == second.keys()
            and all(
                equal(first[key], second[key])
                for key in first
            )
        )

    if isinstance(first, (list, tuple)):
        return (
            type(first) is type(second)
            and len(first) == len(second)
            and all(
                equal(a, b)
                for a, b in zip(first, second)
            )
        )

    return first == second


def populate_optimizer_states(trainer):

    # Populate all five actor optimizer states.
    for name, actor in trainer.actors.items():

        optimizer = trainer.actor_optimizers[name]

        optimizer.zero_grad()

        sample = torch.randn(4, 16)

        loss = actor(sample).pow(2).mean()

        loss.backward()
        optimizer.step()

    # Populate central critic optimizer state.
    trainer.critic_optimizer.zero_grad()

    sample_state = torch.randn(4, 80)

    critic_loss = trainer.critic(sample_state).pow(2).mean()

    critic_loss.backward()
    trainer.critic_optimizer.step()


def snapshot_actor_weights(trainer):

    return {
        name: {
            key: value.detach().clone()
            for key, value in actor.state_dict().items()
        }
        for name, actor in trainer.actors.items()
    }


def snapshot_critic_weights(trainer):

    return {
        key: value.detach().clone()
        for key, value in trainer.critic.state_dict().items()
    }


def snapshot_actor_optimizers(trainer):

    return {
        name: copy.deepcopy(optimizer.state_dict())
        for name, optimizer in trainer.actor_optimizers.items()
    }


def run_test():

    print("\n========================================")
    print(" SAGE-DEFENCE RESTART RECOVERY TEST")
    print("========================================\n")

    torch.manual_seed(1234)

    with tempfile.TemporaryDirectory(
        prefix="sage_restart_test_"
    ) as temporary_directory:

        # ------------------------------------
        # PHASE 1: CREATE FIRST POLICY
        # ------------------------------------

        trainer1 = create_trainer()

        populate_optimizer_states(trainer1)

        expected_actors = snapshot_actor_weights(trainer1)
        expected_critic = snapshot_critic_weights(trainer1)

        expected_actor_optimizers = (
            snapshot_actor_optimizers(trainer1)
        )

        expected_critic_optimizer = copy.deepcopy(
            trainer1.critic_optimizer.state_dict()
        )

        manager1 = PolicyVersionManager(
            checkpoint_dir=temporary_directory
        )

        continual1 = ContinualLearningManager(
            replay_capacity=100,
            historical_ratio=0.5,
            seed=42
        )

        controller1 = CandidateAdaptationController(
            active_trainer=trainer1,
            continual_learning_manager=continual1,
            policy_version_manager=manager1
        )

        result1 = controller1.initialise_active_policy()

        assert result1["status"] == "INITIALISED"

        saved_version = manager1.active_version

        assert saved_version is not None

        print("[PASS] Initial active policy saved")
        print("[INFO] Policy version:", saved_version)

        # ------------------------------------
        # PHASE 2: SIMULATE APPLICATION RESTART
        # ------------------------------------

        del controller1
        del manager1
        del continual1
        del trainer1

        trainer2 = create_trainer()

        manager2 = PolicyVersionManager(
            checkpoint_dir=temporary_directory
        )

        continual2 = ContinualLearningManager(
            replay_capacity=100,
            historical_ratio=0.5,
            seed=42
        )

        controller2 = CandidateAdaptationController(
            active_trainer=trainer2,
            continual_learning_manager=continual2,
            policy_version_manager=manager2
        )

        assert manager2.active_version == saved_version

        print("[PASS] Active policy metadata recovered")

        # ------------------------------------
        # PHASE 3: RESTORE POLICY
        # ------------------------------------

        result2 = controller2.initialise_active_policy()

        assert result2["status"] == "INITIALISED"
        assert result2["active_version"] == saved_version

        print("[PASS] Restart initialization completed")

        # ------------------------------------
        # PHASE 4: VERIFY ACTOR NETWORKS
        # ------------------------------------

        actual_actors = snapshot_actor_weights(trainer2)

        for name in AGENT_NAMES:

            for key in expected_actors[name]:

                assert torch.equal(
                    actual_actors[name][key],
                    expected_actors[name][key]
                ), f"Actor restoration failed: {name}, {key}"

        print("[PASS] All five actor networks restored")

        # ------------------------------------
        # PHASE 5: VERIFY CENTRAL CRITIC
        # ------------------------------------

        actual_critic = snapshot_critic_weights(trainer2)

        for key in expected_critic:

            assert torch.equal(
                actual_critic[key],
                expected_critic[key]
            ), f"Critic restoration failed: {key}"

        print("[PASS] Central critic restored")

        # ------------------------------------
        # PHASE 6: VERIFY ACTOR OPTIMIZERS
        # ------------------------------------

        for name, optimizer in trainer2.actor_optimizers.items():

            assert equal(
                optimizer.state_dict(),
                expected_actor_optimizers[name]
            ), f"Actor optimizer restoration failed: {name}"

            print(f"[PASS] Actor optimizer restored: {name}")

        # ------------------------------------
        # PHASE 7: VERIFY CRITIC OPTIMIZER
        # ------------------------------------

        assert equal(
            trainer2.critic_optimizer.state_dict(),
            expected_critic_optimizer
        ), "Central critic optimizer restoration failed"

        print("[PASS] Central critic optimizer restored")

        # ------------------------------------
        # FINAL RESULT
        # ------------------------------------

        print("\n========================================")
        print(" RESTART RECOVERY TEST PASSED")
        print("========================================\n")


if __name__ == "__main__":
    run_test()
