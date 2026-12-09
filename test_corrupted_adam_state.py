
import copy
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


def snapshot_trainer(trainer):

    return {
        "actors": {
            name: copy.deepcopy(actor.state_dict())
            for name, actor in trainer.actors.items()
        },
        "critic": copy.deepcopy(
            trainer.critic.state_dict()
        ),
        "actor_optimizers": {
            name: copy.deepcopy(optimizer.state_dict())
            for name, optimizer
            in trainer.actor_optimizers.items()
        },
        "critic_optimizer": copy.deepcopy(
            trainer.critic_optimizer.state_dict()
        )
    }


def verify_trainer_unchanged(trainer, expected):

    actual = snapshot_trainer(trainer)

    assert equal(
        actual["actors"],
        expected["actors"]
    ), "Actor weights changed after failed recovery"

    assert equal(
        actual["critic"],
        expected["critic"]
    ), "Critic weights changed after failed recovery"

    assert equal(
        actual["actor_optimizers"],
        expected["actor_optimizers"]
    ), "Actor optimizer states changed after failed recovery"

    assert equal(
        actual["critic_optimizer"],
        expected["critic_optimizer"]
    ), "Critic optimizer state changed after failed recovery"


def test_corrupted_adam_state():

    print("\n[TEST] Corrupted Adam exp_avg recovery")

    torch.manual_seed(1234)

    with tempfile.TemporaryDirectory(
        prefix="sage_corrupted_adam_"
    ) as temporary_directory:

        checkpoint_dir = Path(temporary_directory)

        # ----------------------------------------
        # PHASE 1: CREATE A VALID ACTIVE CHECKPOINT
        # ----------------------------------------

        initial_controller, initial_manager = (
            create_controller(checkpoint_dir)
        )

        initial_trainer = initial_controller.active_trainer

        # Populate Adam optimizer states.
        for name, actor in initial_trainer.actors.items():

            optimizer = initial_trainer.actor_optimizers[name]

            optimizer.zero_grad()

            sample = torch.randn(4, 16)

            loss = actor(sample).pow(2).mean()

            loss.backward()
            optimizer.step()

        initial_trainer.critic_optimizer.zero_grad()

        sample_state = torch.randn(4, 80)

        critic_loss = (
            initial_trainer.critic(sample_state).pow(2).mean()
        )

        critic_loss.backward()
        initial_trainer.critic_optimizer.step()

        initial_controller.initialise_active_policy()

        version_id = initial_manager.active_version

        assert version_id is not None

        checkpoint_path = initial_manager._checkpoint_path(
            version_id
        )

        print("[PASS] Valid checkpoint created")
        print("[INFO] Version:", version_id)

        # ----------------------------------------
        # PHASE 2: CORRUPT ONE ADAM STATE TENSOR
        # ----------------------------------------

        checkpoint = torch.load(
            checkpoint_path,
            map_location="cpu",
            weights_only=True
        )

        optimizer_state = checkpoint["trainer_state"][
            "actor_optimizers"
        ]["blue_agent_0"]

        assert optimizer_state["state"], (
            "Adam optimizer state is empty; "
            "cannot perform corruption test"
        )

        first_state = next(
            iter(optimizer_state["state"].values())
        )

        assert "exp_avg" in first_state, (
            "Adam exp_avg tensor not found"
        )

        original_shape = tuple(
            first_state["exp_avg"].shape
        )

        print("[INFO] Original exp_avg shape:", original_shape)

        # Change the tensor shape deliberately.
        first_state["exp_avg"] = torch.zeros(1)

        torch.save(checkpoint, checkpoint_path)

        print("[PASS] Adam exp_avg tensor deliberately corrupted")

        # ----------------------------------------
        # PHASE 3: CREATE FRESH RECOVERY CONTROLLER
        # ----------------------------------------

        recovery_controller, recovery_manager = (
            create_controller(checkpoint_dir)
        )

        recovery_trainer = recovery_controller.active_trainer

        assert recovery_manager.active_version == version_id

        # Snapshot the fresh trainer before recovery.
        before_recovery = snapshot_trainer(
            recovery_trainer
        )

        print("[PASS] Fresh recovery controller created")

        # ----------------------------------------
        # PHASE 4: ATTEMPT RECOVERY
        # ----------------------------------------

        rejected = False

        try:
            recovery_controller.initialise_active_policy()

        except Exception as error:

            rejected = True

            print(
                "[PASS] Corrupted optimizer state rejected:",
                type(error).__name__
            )

            print("[INFO] Error:", str(error))

        assert rejected, (
            "Recovery unexpectedly accepted the corrupted "
            "Adam optimizer state"
        )

        # ----------------------------------------
        # PHASE 5: VERIFY FAILURE SAFETY
        # ----------------------------------------

        assert recovery_controller.active_initialised is False, (
            "Controller became initialized after failed recovery"
        )

        print("[PASS] Controller remained uninitialized")

        verify_trainer_unchanged(
            recovery_trainer,
            before_recovery
        )

        print("[PASS] All actor weights remained unchanged")
        print("[PASS] Critic weights remained unchanged")
        print("[PASS] Actor optimizer states remained unchanged")
        print("[PASS] Critic optimizer state remained unchanged")

        print("\n[RESULT] CORRUPTED ADAM STATE TEST PASSED")


if __name__ == "__main__":

    print("=" * 60)
    print(" SAGE-DEFENCE CORRUPTED ADAM STATE RECOVERY TEST")
    print("=" * 60)

    test_corrupted_adam_state()

    print("\n" + "=" * 60)
    print(" TEST EXECUTION COMPLETED")
    print("=" * 60)
