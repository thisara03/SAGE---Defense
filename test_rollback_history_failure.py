
import shutil
import tempfile

import torch

from mappo.actor_network import ActorNetwork
from mappo.central_critic import CentralCritic
from mappo.trainer import MAPPOTrainer

from continual_learning.continual_learning_manager import (
    ContinualLearningManager,
)
from continual_learning.policy_version_manager import (
    PolicyVersionManager,
)
from continual_learning.candidate_adaptation_controller import (
    CandidateAdaptationController,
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
        name: ActorNetwork(observation_size=16, action_size=8)
        for name in AGENT_NAMES
    }

    critic = CentralCritic(state_size=80)

    return MAPPOTrainer(
        actors=actors,
        critic=critic,
        epochs=2,
    )


def populate_optimizer_states(trainer):
    """Create real Adam state so restoration checks are meaningful."""
    optimizers = list(trainer.actor_optimizers.values())
    optimizers.append(trainer.critic_optimizer)

    for optimizer in optimizers:
        optimizer.zero_grad(set_to_none=True)

        for group in optimizer.param_groups:
            for parameter in group["params"]:
                parameter.grad = torch.ones_like(parameter)

        optimizer.step()
        optimizer.zero_grad(set_to_none=True)


def assert_nested_equal(actual, expected, path="state"):
    if torch.is_tensor(actual):
        assert torch.is_tensor(expected), (
            f"{path}: tensor type mismatch"
        )

        assert torch.equal(actual, expected), (
            f"{path}: tensor mismatch"
        )

    elif isinstance(actual, dict):
        assert isinstance(expected, dict), (
            f"{path}: dict type mismatch"
        )

        assert actual.keys() == expected.keys(), (
            f"{path}: dict keys mismatch"
        )

        for key in actual:
            assert_nested_equal(
                actual[key],
                expected[key],
                f"{path}.{key}",
            )

    elif isinstance(actual, (list, tuple)):
        assert isinstance(expected, type(actual)), (
            f"{path}: sequence type mismatch"
        )

        assert len(actual) == len(expected), (
            f"{path}: sequence length mismatch"
        )

        for index, (left, right) in enumerate(zip(actual, expected)):
            assert_nested_equal(
                left,
                right,
                f"{path}[{index}]",
            )

    else:
        assert actual == expected, (
            f"{path}: {actual!r} != {expected!r}"
        )


def create_and_promote_second_policy(
    active_trainer,
    policy_manager,
    controller,
):
    drift_event = {
        "event_id": "DRIFT-ROLLBACK-SETUP-0001",
        "stream_id": "blue_team_episode_reward",
        "timestamp": "2026-12-07T00:00:00+00:00",
        "detector": "ADWIN",
    }

    drift_result = (
        controller.continual_learning_manager.handle_drift_event(
            drift_event
        )
    )

    assert drift_result["accepted"] is True

    candidate_result = controller.create_candidate(
        drift_result["adaptation_request"]
    )

    assert candidate_result["status"] == "CANDIDATE_CREATED"

    candidate_version = controller.candidate_version
    assert candidate_version is not None

    with torch.no_grad():
        for actor in controller.candidate_trainer.actors.values():
            for parameter in actor.parameters():
                parameter.add_(0.023)

    policy_manager.refresh_candidate_checkpoint(
        controller.candidate_trainer,
        candidate_version,
    )

    evaluation = controller.record_candidate_evaluation(
        metrics={
            "attack_success_rate": 0.10,
            "unsafe_action_rate": 0.00,
            "availability": 1.00,
        },
        approved=True,
        reason="Approved rollback test setup",
    )

    assert evaluation["approved"] is True

    promotion_result = controller.promote_candidate()

    assert promotion_result["status"] == "PROMOTED"

    assert (
        policy_manager.get_active_version()
        == candidate_version
    )

    return candidate_version


def run_test():
    print("\n==================================================")
    print(" SAGE-DEFENCE ROLLBACK HISTORY-FAILURE TEST")
    print("==================================================")

    temporary_directory = tempfile.mkdtemp(
        prefix="sage_rollback_history_failure_"
    )

    try:
        active_trainer = create_trainer()

        continual_manager = ContinualLearningManager(
            replay_capacity=100,
            historical_ratio=0.5,
            seed=42,
        )

        policy_manager = PolicyVersionManager(
            checkpoint_dir=temporary_directory,
        )

        controller = CandidateAdaptationController(
            active_trainer=active_trainer,
            continual_learning_manager=continual_manager,
            policy_version_manager=policy_manager,
        )

        controller.initialise_active_policy()

        original_version = policy_manager.get_active_version()
        assert original_version is not None

        # Promote a second policy normally.
        # The original policy becomes SUPERSEDED and is a valid
        # approved rollback target.
        second_version = create_and_promote_second_policy(
            active_trainer,
            policy_manager,
            controller,
        )

        assert second_version != original_version

        assert (
            policy_manager.get_version(original_version)["status"]
            == "SUPERSEDED"
        )

        # Ensure optimizer snapshots contain real Adam state.
        populate_optimizer_states(active_trainer)

        metadata_before = policy_manager._snapshot_metadata()

        trainer_before = policy_manager._collect_trainer_state(
            active_trainer
        )

        # Inject a history persistence failure.
        def fail_history_save():
            raise OSError(
                "Injected rollback history persistence failure"
            )

        policy_manager._save_history = fail_history_save

        try:
            policy_manager.rollback(
                trainer=active_trainer,
                version_id=original_version,
            )

            raise AssertionError(
                "Rollback unexpectedly succeeded"
            )

        except OSError as error:
            assert (
                "Injected rollback history persistence failure"
                in str(error)
            )

            print(
                "[PASS] Injected history-save OSError was raised"
            )

        metadata_after = policy_manager._snapshot_metadata()

        trainer_after = policy_manager._collect_trainer_state(
            active_trainer
        )

        assert_nested_equal(
            metadata_after,
            metadata_before,
            "metadata",
        )

        print("[PASS] Version metadata restored exactly")

        assert_nested_equal(
            trainer_after,
            trainer_before,
            "trainer",
        )

        print("[PASS] All actor and critic weights restored")

        print(
            "[PASS] All actor and critic optimizer states restored"
        )

        assert (
            policy_manager.get_active_version()
            == second_version
        )

        assert (
            policy_manager.get_version(original_version)["status"]
            == "SUPERSEDED"
        )

        assert (
            policy_manager.get_version(second_version)["status"]
            == "ACTIVE"
        )

        assert policy_manager._recovery_required is False

        print("[PASS] Active policy and version statuses unchanged")

        print(
            "[PASS] Manager did not enter recovery-required state"
        )

        print(
            "\n[RESULT] ROLLBACK HISTORY-FAILURE TEST PASSED"
        )

    finally:
        shutil.rmtree(
            temporary_directory,
            ignore_errors=True,
        )


if __name__ == "__main__":
    run_test()
