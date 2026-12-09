
import tempfile
from pathlib import Path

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


def create_controller(checkpoint_dir):
    trainer = create_trainer()

    manager = PolicyVersionManager(
        checkpoint_dir=str(checkpoint_dir)
    )

    continual_manager = ContinualLearningManager()

    controller = CandidateAdaptationController(
        active_trainer=trainer,
        continual_learning_manager=continual_manager,
        policy_version_manager=manager
    )

    return controller, manager


def snapshot_model(model):
    """Create an independent snapshot of model parameters and buffers."""
    return {
        name: tensor.detach().clone()
        for name, tensor in model.state_dict().items()
    }


def assert_model_unchanged(model, snapshot, model_name):
    """Verify that a model has not changed."""
    current_state = model.state_dict()

    assert current_state.keys() == snapshot.keys(), (
        f"{model_name} state keys changed."
    )

    for name, original_value in snapshot.items():
        assert torch.equal(
            current_state[name],
            original_value
        ), f"{model_name} changed: {name}"


def snapshot_optimizer(optimizer):
    """Create a deep copy of an optimizer state."""
    return {
        "state": {
            parameter_id: {
                key: (
                    value.detach().clone()
                    if isinstance(value, torch.Tensor)
                    else value
                )
                for key, value in state.items()
            }
            for parameter_id, state in optimizer.state.items()
        },
        "param_groups": [
            {
                key: (
                    list(value)
                    if isinstance(value, list)
                    else value
                )
                for key, value in group.items()
            }
            for group in optimizer.param_groups
        ]
    }


def assert_optimizer_unchanged(
    optimizer,
    snapshot,
    optimizer_name
):
    """Verify optimizer state and parameter groups are unchanged."""

    current_state = optimizer.state

    assert len(current_state) == len(snapshot["state"]), (
        f"{optimizer_name} state count changed."
    )

    for parameter_id, original_state in snapshot["state"].items():
        assert parameter_id in current_state, (
            f"{optimizer_name} parameter state disappeared."
        )

        current_parameter_state = current_state[parameter_id]

        assert current_parameter_state.keys() == original_state.keys(), (
            f"{optimizer_name} state keys changed."
        )

        for key, original_value in original_state.items():
            current_value = current_parameter_state[key]

            if isinstance(original_value, torch.Tensor):
                assert isinstance(current_value, torch.Tensor)
                assert torch.equal(
                    current_value,
                    original_value
                ), (
                    f"{optimizer_name} changed: {key}"
                )
            else:
                assert current_value == original_value, (
                    f"{optimizer_name} changed: {key}"
                )

    current_groups = optimizer.param_groups
    original_groups = snapshot["param_groups"]

    assert len(current_groups) == len(original_groups), (
        f"{optimizer_name} parameter-group count changed."
    )

    for current_group, original_group in zip(
        current_groups,
        original_groups
    ):
        assert current_group.keys() == original_group.keys(), (
            f"{optimizer_name} parameter-group keys changed."
        )

        for key, original_value in original_group.items():
            current_value = current_group[key]

            if isinstance(original_value, list):
                assert current_value == original_value, (
                    f"{optimizer_name} parameter group changed: {key}"
                )
            else:
                assert current_value == original_value, (
                    f"{optimizer_name} parameter group changed: {key}"
                )


def test_invalid_optimizer_state():
    print("\n[TEST] Invalid actor optimizer parameter groups")

    with tempfile.TemporaryDirectory(
        prefix="sage_invalid_optimizer_"
    ) as temp_dir:

        checkpoint_dir = Path(temp_dir)

        # Create an initial approved checkpoint.
        initial_controller, initial_manager = create_controller(
            checkpoint_dir
        )

        initial_controller.initialise_active_policy()

        version_id = initial_manager.active_version

        checkpoint_path = initial_manager._checkpoint_path(
            version_id
        )

        # Load the temporary checkpoint.
        checkpoint = torch.load(
            checkpoint_path,
            map_location="cpu",
            weights_only=True
        )

        optimizer_state = checkpoint["trainer_state"][
            "actor_optimizers"
        ]["blue_agent_0"]

        original_group_count = len(
            optimizer_state["param_groups"]
        )

        print(
            "[INFO] Original parameter groups:",
            original_group_count
        )

        # Deliberately remove all parameter groups.
        optimizer_state["param_groups"] = []

        torch.save(checkpoint, checkpoint_path)

        # Create a fresh controller and attempt recovery.
        recovery_controller, recovery_manager = create_controller(
            checkpoint_dir
        )

        assert recovery_manager.active_version == version_id

        trainer = recovery_controller.active_trainer

        # Snapshot all actor networks.
        actor_snapshots = {
            name: snapshot_model(actor)
            for name, actor in trainer.actors.items()
        }

        # Snapshot central critic.
        critic_snapshot = snapshot_model(trainer.critic)

        # Snapshot all actor optimizers.
        actor_optimizer_snapshots = {
            name: snapshot_optimizer(optimizer)
            for name, optimizer in trainer.actor_optimizers.items()
        }

        # Snapshot central critic optimizer.
        critic_optimizer_snapshot = snapshot_optimizer(
            trainer.critic_optimizer
        )

        # Attempt recovery.
        try:
            recovery_controller.initialise_active_policy()

        except ValueError as error:
            print(
                "[PASS] Invalid optimizer state rejected:",
                type(error).__name__
            )
            print("[INFO] Error:", str(error))

        else:
            raise AssertionError(
                "Invalid optimizer parameter groups were not rejected."
            )

        # Controller must remain uninitialized.
        assert recovery_controller.active_initialised is False

        print(
            "[PASS] Controller remained uninitialized "
            "after optimizer restoration failure"
        )

        # Verify all actor networks remain unchanged.
        for name, actor in trainer.actors.items():
            assert_model_unchanged(
                actor,
                actor_snapshots[name],
                f"Actor {name}"
            )

        print("[PASS] All five actor networks remained unchanged")

        # Verify central critic remains unchanged.
        assert_model_unchanged(
            trainer.critic,
            critic_snapshot,
            "Central critic"
        )

        print("[PASS] Central critic weights remained unchanged")

        # Verify every actor optimizer remains unchanged.
        for name, optimizer in trainer.actor_optimizers.items():
            assert_optimizer_unchanged(
                optimizer,
                actor_optimizer_snapshots[name],
                f"Actor optimizer {name}"
            )

        print("[PASS] All actor optimizer states remained unchanged")

        # Verify central critic optimizer remains unchanged.
        assert_optimizer_unchanged(
            trainer.critic_optimizer,
            critic_optimizer_snapshot,
            "Central critic optimizer"
        )

        print("[PASS] Central critic optimizer state remained unchanged")


if __name__ == "__main__":
    print("=" * 55)
    print(" SAGE-DEFENCE INVALID OPTIMIZER RECOVERY TEST")
    print("=" * 55)

    test_invalid_optimizer_state()

    print("\n" + "=" * 55)
    print(" INVALID OPTIMIZER TEST COMPLETED")
    print("=" * 55)
