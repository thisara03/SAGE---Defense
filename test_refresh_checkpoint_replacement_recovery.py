import shutil
import tempfile
from pathlib import Path
from unittest.mock import patch

import torch

from mappo.actor_network import ActorNetwork
from mappo.central_critic import CentralCritic
from mappo.trainer import MAPPOTrainer
from continual_learning.policy_version_manager import PolicyVersionManager


AGENT_NAMES = [
    "blue_agent_0",
    "blue_agent_1",
    "blue_agent_2",
    "blue_agent_3",
    "blue_agent_4",
]


def create_trainer():
    actors = {
        name: ActorNetwork(observation_size=16, action_size=8)
        for name in AGENT_NAMES
    }
    critic = CentralCritic(state_size=80)
    return MAPPOTrainer(actors=actors, critic=critic, epochs=2)


def create_candidate(manager, trainer):
    approved_result = manager.save_checkpoint(
        trainer,
        checkpoint_type="approved",
        description="Refresh replacement failure baseline",
    )
    approved_version = (
        approved_result["version_id"]
        if isinstance(approved_result, dict)
        else approved_result
    )

    with torch.no_grad():
        for actor in trainer.actors.values():
            for parameter in actor.parameters():
                parameter.add_(0.01)

    candidate_result = manager.save_checkpoint(
        trainer,
        checkpoint_type="candidate",
        description="Refresh replacement failure candidate",
        parent_version=approved_version,
    )
    candidate_version = (
        candidate_result["version_id"]
        if isinstance(candidate_result, dict)
        else candidate_result
    )
    return candidate_version


def assert_no_transaction_files(checkpoint_path, history_path):
    for path in (
        checkpoint_path.with_suffix(".tmp"),
        checkpoint_path.with_suffix(".restore.tmp"),
        history_path.with_suffix(".restore.tmp"),
    ):
        assert not path.exists(), f"Transaction file remains: {path}"


def run_tests():
    print("\n====================================================")
    print(" SAGE-DEFENCE REFRESH REPLACEMENT / RECOVERY TESTS")
    print("====================================================")

    temporary_directory = tempfile.mkdtemp(
        prefix="sage_refresh_replace_failure_"
    )

    try:
        trainer = create_trainer()
        manager = PolicyVersionManager(
            checkpoint_dir=temporary_directory
        )
        candidate_version = create_candidate(manager, trainer)

        checkpoint_path = manager._checkpoint_path(candidate_version)
        history_path = manager.history_file
        original_replace = Path.replace

        checkpoint_before = checkpoint_path.read_bytes()
        history_before = history_path.read_bytes()
        metadata_before = manager._snapshot_metadata()

        # TEST 1: Installing the newly serialized checkpoint fails.
        checkpoint_temp = checkpoint_path.with_suffix(".tmp")

        def fail_install_once(self, target):
            if self == checkpoint_temp:
                raise OSError("Injected checkpoint replacement failure")
            return original_replace(self, target)

        with patch.object(Path, "replace", new=fail_install_once):
            try:
                manager.refresh_candidate_checkpoint(
                    trainer,
                    candidate_version,
                )
                raise AssertionError("Refresh unexpectedly succeeded")
            except OSError as error:
                assert "Injected checkpoint replacement failure" in str(error)

        assert checkpoint_path.read_bytes() == checkpoint_before
        assert history_path.read_bytes() == history_before
        assert manager._snapshot_metadata() == metadata_before
        assert manager._recovery_required is False
        assert_no_transaction_files(checkpoint_path, history_path)
        print("[PASS] Checkpoint replacement failure restored original state")

        # TEST 2: Checkpoint installation and checkpoint restoration both fail.
        checkpoint_restore_temp = checkpoint_path.with_suffix(".restore.tmp")

        def fail_install_and_restore(self, target):
            if self == checkpoint_temp:
                raise OSError("Injected checkpoint replacement failure")
            if self == checkpoint_restore_temp:
                raise OSError("Injected checkpoint restoration failure")
            return original_replace(self, target)

        with patch.object(Path, "replace", new=fail_install_and_restore):
            try:
                manager.refresh_candidate_checkpoint(
                    trainer,
                    candidate_version,
                )
                raise AssertionError("Refresh unexpectedly succeeded")
            except RuntimeError as error:
                assert "recovery was incomplete" in str(error).lower()
                assert "checkpoint restoration failed" in str(error).lower()

        # The original checkpoint remains unchanged because the initial
        # replacement failed before it could replace the destination.
        assert checkpoint_path.read_bytes() == checkpoint_before
        assert history_path.read_bytes() == history_before
        assert manager._snapshot_metadata() == metadata_before
        assert manager._recovery_required is True
        assert_no_transaction_files(checkpoint_path, history_path)
        print("[PASS] Recovery failure set recovery-required protection")

        # Confirm a policy operation is blocked after incomplete recovery.
        try:
            manager.save_checkpoint(
                trainer,
                checkpoint_type="candidate",
                description="This operation must be blocked",
            )
            raise AssertionError("Policy operation was not blocked")
        except RuntimeError as error:
            assert "requires reinitialization" in str(error).lower()

        print("[PASS] Policy operations blocked after incomplete recovery")
        print("\n[RESULT] ALL REPLACEMENT / RECOVERY TESTS PASSED")

    finally:
        shutil.rmtree(temporary_directory, ignore_errors=True)


if __name__ == "__main__":
    run_tests()
