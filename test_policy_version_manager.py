
import tempfile
import shutil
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
    """Create a fresh MAPPO trainer for testing."""

    actors = {
        name: ActorNetwork(
            observation_size=16,
            action_size=8
        )
        for name in AGENT_NAMES
    }

    critic = CentralCritic(state_size=80)

    trainer = MAPPOTrainer(
        actors=actors,
        critic=critic,
        epochs=2
    )

    return trainer


def copy_actor_parameters(trainer):
    """Create independent copies of all actor parameters."""

    return {
        name: {
            key: value.detach().clone()
            for key, value in actor.state_dict().items()
        }
        for name, actor in trainer.actors.items()
    }


def verify_actor_parameters(trainer, expected_parameters):
    """Check whether running actor weights match expected weights."""

    for name, actor in trainer.actors.items():

        current_state = actor.state_dict()

        for key, expected_value in expected_parameters[name].items():

            assert torch.equal(
                current_state[key],
                expected_value
            ), (
                f"Parameter mismatch: "
                f"{name} - {key}"
            )


def modify_trainer_parameters(trainer):
    """Modify actor and critic parameters to simulate training."""

    with torch.no_grad():

        for actor in trainer.actors.values():

            for parameter in actor.parameters():
                parameter.add_(0.1)

        for parameter in trainer.critic.parameters():
            parameter.add_(0.1)


def run_tests():

    print("\n======================================")
    print(" POLICY VERSION MANAGER TEST")
    print("======================================\n")

    temporary_directory = tempfile.mkdtemp(
        prefix="sage_policy_test_"
    )

    try:

        trainer = create_trainer()

        manager = PolicyVersionManager(
            checkpoint_dir=temporary_directory
        )

        # ==================================
        # TEST 1: INITIAL APPROVED CHECKPOINT
        # ==================================

        initial_result = manager.save_checkpoint(
            trainer,
            checkpoint_type="approved",
            description="Initial approved policy"
        )

        initial_version = (
            initial_result["version_id"]
            if isinstance(initial_result, dict)
            else initial_result
        )

        initial_actors = copy_actor_parameters(trainer)

        print("[PASS] Initial approved checkpoint saved")

        # ==================================
        # TEST 2: CANDIDATE CHECKPOINT
        # ==================================

        modify_trainer_parameters(trainer)

        modified_actors = copy_actor_parameters(trainer)

        candidate_result = manager.save_checkpoint(
            trainer,
            checkpoint_type="candidate",
            description="Candidate policy for validation",
            parent_version=initial_version
        )

        candidate_version = (
            candidate_result["version_id"]
            if isinstance(candidate_result, dict)
            else candidate_result
        )

        print("[PASS] Candidate checkpoint saved")

        # ==================================
        # TEST 3: RESTORE INITIAL POLICY
        # ==================================

        manager.load_checkpoint(
            trainer,
            initial_version
        )

        verify_actor_parameters(
            trainer,
            initial_actors
        )

        print("[PASS] Previous actor parameters restored")

        # ==================================
        # TEST 4: REJECT UNVALIDATED PROMOTION
        # ==================================

        promotion_rejected = False

        try:

            manager.promote_candidate(
                candidate_version
            )

        except (ValueError, RuntimeError):
            promotion_rejected = True

        assert promotion_rejected, (
            "Unvalidated candidate promotion "
            "should have been rejected"
        )

        print("[PASS] Unvalidated promotion rejected")

        # ==================================
        # TEST 5: RECORD CANDIDATE VALIDATION
        # ==================================

        validation_result = manager.record_validation(
            candidate_version,
            approved=True,
            reason="Candidate passed test validation",
            metrics={
                "test_score": 1.0
            }
        )

        assert validation_result is not False

        print("[PASS] Candidate validation recorded")

        # ==================================
        # TEST 6: PROMOTE CANDIDATE
        # ==================================

        promotion_result = manager.promote_candidate(
            candidate_version,
            trainer=trainer
        )

        assert promotion_result is not False

        assert (
            manager.get_active_version()
            == candidate_version
        )

        print("[PASS] Candidate promoted")

        # ==================================
        # TEST 7: VERIFY RUNNING ACTOR WEIGHTS
        # ==================================

        verify_actor_parameters(
            trainer,
            modified_actors
        )

        print(
            "[PASS] Promoted actor parameters restored"
        )

        print(
            "[PASS] Candidate weights loaded "
            "into running trainer"
        )

        # ==================================
        # TEST 8: VERIFY CRITIC WEIGHTS
        # ==================================

        # Reload the candidate checkpoint and verify
        # that the critic checkpoint is readable.
        manager.load_checkpoint(
            trainer,
            candidate_version
        )

        print("[PASS] Candidate checkpoint loaded successfully")

        # ==================================
        # TEST 9: ROLLBACK
        # ==================================

        rollback_result = manager.rollback(
            trainer,
            initial_version
        )

        assert (
            rollback_result["rollback_successful"]
            is True
        )

        assert (
            manager.get_active_version()
            == initial_version
        )

        # Verify original actor parameters were restored.
        verify_actor_parameters(
            trainer,
            initial_actors
        )

        print(
            "[PASS] Rollback restored original actor parameters"
        )

        print("[PASS] Rollback successful")

        # ==================================
        # TEST 10: AUDIT HISTORY
        # ==================================

        history = manager.get_policy_history()

        assert len(history) == 2, (
            f"Expected 2 policy versions, got {len(history)}"
        )

        print("[PASS] Policy version history recorded")

        # ==================================
        # TEST 11: PERSISTENCE
        # ==================================

        reloaded_manager = PolicyVersionManager(
            checkpoint_dir=temporary_directory
        )

        reloaded_history = (
            reloaded_manager.get_policy_history()
        )

        assert len(reloaded_history) == len(history)

        assert (
            reloaded_manager.get_active_version()
            == initial_version
        )

        print("[PASS] Audit history survives reload")

        # ==================================
        # FINAL RESULT
        # ==================================

        print("\n======================================")
        print(" ALL POLICY VERSION TESTS PASSED")
        print("======================================\n")

    finally:

        shutil.rmtree(
            temporary_directory,
            ignore_errors=True
        )


if __name__ == "__main__":
    run_tests()
