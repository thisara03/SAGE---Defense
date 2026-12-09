import pickle
import tempfile
from pathlib import Path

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

    version_manager = PolicyVersionManager(
        checkpoint_dir=str(checkpoint_dir)
    )

    continual_manager = ContinualLearningManager()

    controller = CandidateAdaptationController(
        active_trainer=trainer,
        continual_learning_manager=continual_manager,
        policy_version_manager=version_manager
    )

    return controller, version_manager


def create_active_checkpoint(checkpoint_dir):
    controller, manager = create_controller(checkpoint_dir)

    result = controller.initialise_active_policy()

    assert result["status"] == "INITIALISED"

    version_id = manager.active_version
    checkpoint_path = manager._checkpoint_path(version_id)

    assert checkpoint_path.exists()

    return version_id, checkpoint_path


def test_missing_checkpoint():
    print("\n[TEST 1] Missing active checkpoint")

    with tempfile.TemporaryDirectory(
        prefix="sage_missing_checkpoint_"
    ) as temp_dir:

        checkpoint_dir = Path(temp_dir)

        version_id, checkpoint_path = create_active_checkpoint(
            checkpoint_dir
        )

        checkpoint_path.unlink()

        controller, manager = create_controller(checkpoint_dir)

        assert manager.active_version == version_id

        try:
            controller.initialise_active_policy()
        except FileNotFoundError as error:
            print(
                "[PASS] Missing checkpoint correctly raised:",
                type(error).__name__
            )
        else:
            raise AssertionError(
                "Missing checkpoint was not detected."
            )

        assert controller.active_initialised is False

        print(
            "[PASS] Controller remained uninitialized "
            "after missing checkpoint"
        )


def test_corrupted_checkpoint():
    print("\n[TEST 2] Corrupted active checkpoint")

    with tempfile.TemporaryDirectory(
        prefix="sage_corrupt_checkpoint_"
    ) as temp_dir:

        checkpoint_dir = Path(temp_dir)

        version_id, checkpoint_path = create_active_checkpoint(
            checkpoint_dir
        )

        checkpoint_path.write_bytes(
            b"This is not a valid PyTorch checkpoint."
        )

        controller, manager = create_controller(checkpoint_dir)

        assert manager.active_version == version_id

        try:
            controller.initialise_active_policy()
        except (pickle.UnpicklingError, EOFError, RuntimeError) as error:
            print(
                "[PASS] Corrupted checkpoint correctly raised:",
                type(error).__name__
            )
        else:
            raise AssertionError(
                "Corrupted checkpoint was not detected."
            )

        assert controller.active_initialised is False

        print(
            "[PASS] Controller remained uninitialized "
            "after corrupted checkpoint"
        )


if __name__ == "__main__":
    print("=" * 50)
    print(" SAGE-DEFENCE RESTART FAILURE-HANDLING TEST")
    print("=" * 50)

    test_missing_checkpoint()
    test_corrupted_checkpoint()

    print("\n" + "=" * 50)
    print(" FAILURE-HANDLING TESTS COMPLETED")
    print("=" * 50)
