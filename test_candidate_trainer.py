
import copy
import torch

from mappo.actor_network import ActorNetwork
from mappo.central_critic import CentralCritic
from mappo.trainer import MAPPOTrainer

from continual_learning.candidate_trainer import (
    create_candidate_trainer,
    verify_trainer_isolation,
    verify_initial_weights_match,
)


def create_active_trainer():
    actors = {
        f"blue_agent_{i}": ActorNetwork(
            observation_size=16,
            action_size=8,
            hidden_size=128,
        )
        for i in range(5)
    }

    critic = CentralCritic(
        state_size=80,
        hidden_size=128,
    )

    return MAPPOTrainer(
        actors=actors,
        critic=critic,
        epochs=2,
    )


def snapshot_parameters(trainer):
    snapshot = {}

    for agent_name, actor in trainer.actors.items():
        snapshot[agent_name] = {
            key: value.detach().clone()
            for key, value in actor.state_dict().items()
        }

    snapshot["critic"] = {
        key: value.detach().clone()
        for key, value in trainer.critic.state_dict().items()
    }

    return snapshot


def verify_snapshot_unchanged(trainer, snapshot):
    for agent_name, actor in trainer.actors.items():
        current_state = actor.state_dict()

        for key, original_value in snapshot[agent_name].items():
            if not torch.equal(current_state[key], original_value):
                return False

    current_critic = trainer.critic.state_dict()

    for key, original_value in snapshot["critic"].items():
        if not torch.equal(current_critic[key], original_value):
            return False

    return True


def run_tests():
    active_trainer = create_active_trainer()

    # Test 1: Create candidate trainer.
    candidate_trainer = create_candidate_trainer(active_trainer)
    print("[PASS] Candidate trainer created")

    # Test 2: Initial candidate weights match active weights.
    assert verify_initial_weights_match(
        active_trainer,
        candidate_trainer,
    )
    print("[PASS] Initial candidate weights match active policy")

    # Test 3: Model parameters do not share memory.
    assert verify_trainer_isolation(
        active_trainer,
        candidate_trainer,
    )
    print("[PASS] Active and candidate models are memory-isolated")

    # Save active policy parameters.
    active_snapshot = snapshot_parameters(active_trainer)

    # Test 4: Modify candidate actor parameters.
    with torch.no_grad():
        for actor in candidate_trainer.actors.values():
            for parameter in actor.parameters():
                parameter.add_(0.1)

        for parameter in candidate_trainer.critic.parameters():
            parameter.add_(0.1)

    print("[PASS] Candidate actor and critic parameters modified")

    # Test 5: Active policy must remain unchanged.
    assert verify_snapshot_unchanged(
        active_trainer,
        active_snapshot,
    )
    print("[PASS] Active policy remained unchanged")

    # Test 6: Candidate and active weights should now differ.
    assert not verify_initial_weights_match(
        active_trainer,
        candidate_trainer,
    )
    print("[PASS] Candidate policy changed independently")

    print("\nALL CANDIDATE TRAINER TESTS PASSED")


if __name__ == "__main__":
    run_tests()
