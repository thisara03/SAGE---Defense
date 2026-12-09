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


def assert_nested_equal(actual, expected, path="state"):
    if torch.is_tensor(actual):
        assert torch.is_tensor(expected), f"{path}: tensor type mismatch"
        assert torch.equal(actual, expected), f"{path}: tensor mismatch"
    elif isinstance(actual, dict):
        assert isinstance(expected, dict), f"{path}: dict type mismatch"
        assert actual.keys() == expected.keys(), f"{path}: dict keys mismatch"
        for key in actual:
            assert_nested_equal(actual[key], expected[key], f"{path}.{key}")
    elif isinstance(actual, (list, tuple)):
        assert isinstance(expected, type(actual)), (
            f"{path}: sequence type mismatch"
        )
        assert len(actual) == len(expected), f"{path}: sequence length mismatch"
        for index, (left, right) in enumerate(zip(actual, expected)):
            assert_nested_equal(left, right, f"{path}[{index}]")
    else:
        assert actual == expected, f"{path}: {actual!r} != {expected!r}"


def create_candidate(manager, trainer):
    approved_result = manager.save_checkpoint(
        trainer,
        checkpoint_type="approved",
        description="Refresh transaction test baseline",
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
        description="Refresh transaction test candidate",
        parent_version=approved_version,
    )
    candidate_version = (
        candidate_result["version_id"]
        if isinstance(candidate_result, dict)
        else candidate_result
    )
    return approved_version, candidate_version


def assert_no_transaction_files(checkpoint_path, history_path):
    expected = [
        checkpoint_path.with_suffix(".tmp"),
        checkpoint_path.with_suffix(".restore.tmp"),
        history_path.with_suffix(".restore.tmp"),
    ]
    for path in expected:
        assert not path.exists(), f"Unexpected transaction file remains: {path}"


def run_tests():
    print("\n====================================================")
    print(" SAGE-DEFENCE REFRESH CHECKPOINT TRANSACTION TEST")
    print("====================================================")

    temporary_directory = tempfile.mkdtemp(
        prefix="sage_refresh_transaction_"
    )

    try:
        trainer = create_trainer()
        manager = PolicyVersionManager(
            checkpoint_dir=temporary_directory
        )
        _, candidate_version = create_candidate(manager, trainer)

        checkpoint_path = manager._checkpoint_path(candidate_version)
        history_path = manager.history_file

        # TEST 1: Successful refresh persists the latest trainer state.
        with torch.no_grad():
            for actor in trainer.actors.values():
                for parameter in actor.parameters():
                    parameter.add_(0.025)

        expected_trainer_state = manager._collect_trainer_state(trainer)
        result = manager.refresh_candidate_checkpoint(
            trainer,
            candidate_version,
        )
        assert result == candidate_version

        saved_checkpoint = torch.load(
            checkpoint_path,
            map_location="cpu",
            weights_only=True,
        )
        assert_nested_equal(
            saved_checkpoint["trainer_state"],
            expected_trainer_state,
            "saved_trainer_state",
        )
        assert (
            manager.versions[candidate_version]["checkpoint_updated_at"]
            == saved_checkpoint["updated_at"]
        )
        assert_no_transaction_files(checkpoint_path, history_path)
        print("[PASS] Successful refresh saved latest trainer state and metadata")

        # Capture the stable post-success state for rollback assertions.
        checkpoint_before = checkpoint_path.read_bytes()
        history_before = history_path.read_bytes()
        metadata_before = manager._snapshot_metadata()

        # TEST 2: History persistence failure restores checkpoint and metadata.
        def fail_history_save():
            raise OSError("Injected refresh history persistence failure")

        with patch.object(manager, "_save_history", side_effect=fail_history_save):
            try:
                manager.refresh_candidate_checkpoint(
                    trainer,
                    candidate_version,
                )
                raise AssertionError("Refresh unexpectedly succeeded")
            except OSError as error:
                assert "Injected refresh history persistence failure" in str(error)

        assert checkpoint_path.read_bytes() == checkpoint_before
        assert history_path.read_bytes() == history_before
        assert_nested_equal(
            manager._snapshot_metadata(),
            metadata_before,
            "metadata_after_history_failure",
        )
        assert manager._recovery_required is False
        assert_no_transaction_files(checkpoint_path, history_path)
        print("[PASS] History-save failure restored checkpoint, history and metadata")

        # TEST 3: Checkpoint serialization failure leaves all persisted state intact.
        with patch(
            "continual_learning.policy_version_manager.torch.save",
            side_effect=OSError("Injected checkpoint serialization failure"),
        ):
            try:
                manager.refresh_candidate_checkpoint(
                    trainer,
                    candidate_version,
                )
                raise AssertionError("Refresh unexpectedly succeeded")
            except OSError as error:
                assert "Injected checkpoint serialization failure" in str(error)

        assert checkpoint_path.read_bytes() == checkpoint_before
        assert history_path.read_bytes() == history_before
        assert_nested_equal(
            manager._snapshot_metadata(),
            metadata_before,
            "metadata_after_checkpoint_failure",
        )
        assert manager._recovery_required is False
        assert_no_transaction_files(checkpoint_path, history_path)
        print("[PASS] Checkpoint-save failure preserved checkpoint, history and metadata")

        print("\n[RESULT] ALL REFRESH TRANSACTION TESTS PASSED")

    finally:
        shutil.rmtree(temporary_directory, ignore_errors=True)


if __name__ == "__main__":
    run_tests()
