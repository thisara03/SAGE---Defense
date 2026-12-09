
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
    """Create an independent copy of a model's state dictionary."""
    return {
        name: tensor.detach().clone()
        for name, tensor in model.state_dict().items()
    }


def assert_model_unchanged(model, snapshot, model_name):
    """Verify that every model parameter and buffer is unchanged."""
    current_state = model.state_dict()

    assert current_state.keys() == snapshot.keys(), (
        f"{model_name} state keys changed after failed recovery."
    )

    for parameter_name, original_value in snapshot.items():
        assert torch.equal(
            current_state[parameter_name],
            original_value
        ), (
            f"{model_name} changed after failed recovery: "
            f"{parameter_name}"
        )


def test_invalid_actor_architecture():
    print("\n[TEST] Invalid actor architecture in checkpoint")

    with tempfile.TemporaryDirectory(
        prefix="sage_invalid_architecture_"
    ) as temp_dir:

        checkpoint_dir = Path(temp_dir)

        # Create a valid initial checkpoint.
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

        # Locate the first actor parameter.
        actor_state = checkpoint["trainer_state"]["actors"][
            "blue_agent_0"
        ]

        parameter_name = next(
            name
            for name, tensor in actor_state.items()
            if isinstance(tensor, torch.Tensor)
            and tensor.ndim > 0
            and tensor.shape[0] > 1
        )

        original_tensor = actor_state[parameter_name]

        # Deliberately make its shape incompatible.
        actor_state[parameter_name] = original_tensor[:-1].clone()

        torch.save(checkpoint, checkpoint_path)

        print("[INFO] Modified parameter:", parameter_name)
        print(
            "[INFO] Original shape:",
            tuple(original_tensor.shape)
        )
        print(
            "[INFO] Modified shape:",
            tuple(actor_state[parameter_name].shape)
        )

        # Create a fresh controller and attempt recovery.
        recovery_controller, recovery_manager = create_controller(
            checkpoint_dir
        )

        assert recovery_manager.active_version == version_id

        # Snapshot all actors and the critic before recovery.
        actor_snapshots = {
            agent_name: snapshot_model(actor)
            for agent_name, actor in (
                recovery_controller.active_trainer.actors.items()
            )
        }

        critic_snapshot = snapshot_model(
            recovery_controller.active_trainer.critic
        )

        # Attempt recovery using the deliberately corrupted checkpoint.
        try:
            recovery_controller.initialise_active_policy()

        except (RuntimeError, ValueError) as error:
            print(
                "[PASS] Incompatible actor weights rejected:",
                type(error).__name__
            )

        else:
            raise AssertionError(
                "Invalid actor architecture was not rejected."
            )

        # Controller must remain uninitialized.
        assert recovery_controller.active_initialised is False

        print(
            "[PASS] Controller remained uninitialized "
            "after incompatible actor weights"
        )

        # Verify all five actor networks remain unchanged.
        for agent_name, actor in (
            recovery_controller.active_trainer.actors.items()
        ):
            assert_model_unchanged(
                actor,
                actor_snapshots[agent_name],
                f"Actor {agent_name}"
            )

        print("[PASS] All five actor networks remained unchanged")

        # Verify central critic remains unchanged.
        assert_model_unchanged(
            recovery_controller.active_trainer.critic,
            critic_snapshot,
            "Central critic"
        )

        print("[PASS] Central critic weights remained unchanged")


if __name__ == "__main__":
    print("=" * 55)
    print(" SAGE-DEFENCE INVALID ARCHITECTURE RECOVERY TEST")
    print("=" * 55)

    test_invalid_actor_architecture()

    print("\n" + "=" * 55)
    print(" INVALID ARCHITECTURE TEST COMPLETED")
    print("=" * 55)
