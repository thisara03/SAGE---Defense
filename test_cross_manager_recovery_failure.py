
import copy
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
    "blue_agent_1",
    "blue_agent_2",
    "blue_agent_3",
    "blue_agent_4",
    "blue_agent_5",
]


# ============================================================
# 1. CREATE TRAINER
# ============================================================

def create_trainer():

    actors = {
        name: ActorNetwork(
            observation_size=16,
            action_size=8,
        )
        for name in AGENT_NAMES
    }

    critic = CentralCritic(state_size=80)

    return MAPPOTrainer(
        actors=actors,
        critic=critic,
        epochs=2,
    )


# ============================================================
# 2. CAPTURE TRAINER STATE
# ============================================================

def capture_trainer_state(trainer):

    if isinstance(trainer.actor_optimizers, dict):

        actor_optimizer_states = {
            name: copy.deepcopy(optimizer.state_dict())
            for name, optimizer in trainer.actor_optimizers.items()
        }

    else:

        actor_optimizer_states = [
            copy.deepcopy(optimizer.state_dict())
            for optimizer in trainer.actor_optimizers
        ]

    return {
        "actors": {
            name: copy.deepcopy(actor.state_dict())
            for name, actor in trainer.actors.items()
        },

        "critic": copy.deepcopy(
            trainer.critic.state_dict()
        ),

        "actor_optimizers": actor_optimizer_states,

        "critic_optimizer": copy.deepcopy(
            trainer.critic_optimizer.state_dict()
        ),
    }


# ============================================================
# 3. RECURSIVE STATE COMPARISON
# ============================================================

def assert_nested_equal(left, right, path="root"):

    if isinstance(left, torch.Tensor):

        assert isinstance(right, torch.Tensor), path
        assert torch.equal(left, right), path

        return

    if isinstance(left, dict):

        assert isinstance(right, dict), path
        assert left.keys() == right.keys(), path

        for key in left:

            assert_nested_equal(
                left[key],
                right[key],
                f"{path}.{key}",
            )

        return

    if isinstance(left, (list, tuple)):

        assert isinstance(right, type(left)), path
        assert len(left) == len(right), path

        for index, (a, b) in enumerate(zip(left, right)):

            assert_nested_equal(
                a,
                b,
                f"{path}[{index}]",
            )

        return

    assert left == right, path


# ============================================================
# 4. CREATE TEST ENVIRONMENT
# ============================================================

def create_test_environment():

    temp_dir = tempfile.mkdtemp(
        prefix="sage_recovery_failure_"
    )

    trainer = create_trainer()

    policy_manager = PolicyVersionManager(
        checkpoint_dir=temp_dir,
    )

    continual_manager = ContinualLearningManager()

    controller = CandidateAdaptationController(
        active_trainer=trainer,
        continual_learning_manager=continual_manager,
        policy_version_manager=policy_manager,
    )

    return (
        temp_dir,
        trainer,
        policy_manager,
        continual_manager,
        controller,
    )


# ============================================================
# 5. PREPARE CANDIDATE
# ============================================================

def prepare_candidate(
    trainer,
    policy_manager,
    continual_manager,
    controller,
):

    controller.initialise_active_policy()

    initial_version = policy_manager.get_active_version()

    drift_event = {
        "event_id": "DRIFT-RECOVERY-FAILURE-0001",
        "stream_id": "blue_team_episode_reward",
        "timestamp": "2026-12-07T00:00:00+00:00",
        "detector": "ADWIN",
    }

    drift_result = continual_manager.handle_drift_event(
        drift_event
    )

    request = drift_result["adaptation_request"]

    controller.create_candidate(request)

    candidate_version = controller.candidate_version

    with torch.no_grad():

        for actor in controller.candidate_trainer.actors.values():

            for parameter in actor.parameters():

                parameter.add_(0.01)

        for parameter in controller.candidate_trainer.critic.parameters():

            parameter.add_(0.01)

    policy_manager.refresh_candidate_checkpoint(
        controller.candidate_trainer,
        candidate_version,
    )

    controller.record_candidate_evaluation(
        metrics={
            "attack_success_rate": 0.10,
            "unsafe_action_rate": 0.00,
            "availability": 1.00,
        },
        approved=True,
        reason="Recovery failure injection test",
    )

    return (
        initial_version,
        candidate_version,
        request["request_id"],
    )


# ============================================================
# 6. RECOVERY FAILURE TEST
# ============================================================

def run_recovery_failure_test():

    print("\nSCENARIO: PROMOTION FAILURE AND ROLLBACK FAILURE")

    (
        temp_dir,
        trainer,
        policy_manager,
        continual_manager,
        controller,
    ) = create_test_environment()

    try:

        (
            initial_version,
            candidate_version,
            request_id,
        ) = prepare_candidate(
            trainer,
            policy_manager,
            continual_manager,
            controller,
        )

        # Capture original state before promotion.

        trainer_before = capture_trainer_state(trainer)

        metadata_before = (
            policy_manager._snapshot_metadata()
        )

        cl_before = (
            continual_manager._snapshot_promotion_state()
        )

        # ----------------------------------------------------
        # Inject promotion failure
        # ----------------------------------------------------

        original_promote = continual_manager.promote_policy

        def injected_promotion_failure(request_id):

            raise OSError(
                "Injected continual-learning promotion failure"
            )

        continual_manager.promote_policy = (
            injected_promotion_failure
        )

        # ----------------------------------------------------
        # Inject rollback failure
        # ----------------------------------------------------

        original_restore = (
            continual_manager._restore_promotion_state
        )

        def injected_restore_failure(snapshot):

            raise RuntimeError(
                "Injected continual-learning restoration failure"
            )

        continual_manager._restore_promotion_state = (
            injected_restore_failure
        )

        try:

            controller.promote_candidate()

            raise AssertionError(
                "Expected cross-manager recovery failure"
            )

        except RuntimeError as error:

            print(
                "[PASS] Recovery failure was detected:",
                error,
            )

        finally:

            # Restore original methods.

            continual_manager.promote_policy = original_promote

            continual_manager._restore_promotion_state = (
                original_restore
            )

        # ----------------------------------------------------
        # Verify recovery flags
        # ----------------------------------------------------

        assert controller._recovery_required is True

        print(
            "[PASS] Controller recovery-required flag enabled"
        )

        assert policy_manager._recovery_required is True

        print(
            "[PASS] Policy manager recovery-required flag enabled"
        )

        # ----------------------------------------------------
        # Verify independent rollback operations
        # ----------------------------------------------------

        assert_nested_equal(
            trainer_before,
            capture_trainer_state(trainer),
        )

        print(
            "[PASS] Trainer restoration was attempted and succeeded"
        )

        assert_nested_equal(
            metadata_before,
            policy_manager._snapshot_metadata(),
        )

        print(
            "[PASS] Policy metadata restored"
        )

        assert_nested_equal(
            cl_before,
            continual_manager._snapshot_promotion_state(),
        )

        print(
            "[PASS] Continual-learning state remained unchanged "
            "because its promotion failure occurred before mutation"
        )

        # ----------------------------------------------------
        # Verify candidate is retained
        # ----------------------------------------------------

        assert controller.has_candidate()

        assert controller.candidate_version == candidate_version

        print(
            "[PASS] Candidate state retained for recovery"
        )

        # ----------------------------------------------------
        # Verify further promotion is blocked
        # ----------------------------------------------------

        try:

            controller.promote_candidate()

            raise AssertionError(
                "Further promotion should have been blocked"
            )

        except RuntimeError as error:

            print(
                "[PASS] Further promotion correctly blocked:",
                error,
            )

        assert policy_manager.active_version == initial_version

        print(
            "[PASS] Original active version pointer preserved"
        )

        assert policy_manager.candidate_version == candidate_version

        print(
            "[PASS] Candidate version pointer preserved"
        )

        print(
            "\n[RESULT] RECOVERY FAILURE TEST PASSED"
        )

    finally:

        shutil.rmtree(
            temp_dir,
            ignore_errors=True,
        )


# ============================================================
# 7. MAIN
# ============================================================

if __name__ == "__main__":

    run_recovery_failure_test()

    print(
        "\nRECOVERY FAILURE TEST COMPLETED"
    )
