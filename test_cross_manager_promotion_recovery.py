
import copy
import shutil
import tempfile

import torch

import continual_learning.continual_learning_manager as clm_module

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
# 1. TRAINER CREATION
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

    actor_optimizers = trainer.actor_optimizers

    if isinstance(actor_optimizers, dict):

        actor_optimizer_states = {
            name: copy.deepcopy(optimizer.state_dict())
            for name, optimizer in actor_optimizers.items()
        }

    else:

        actor_optimizer_states = [
            copy.deepcopy(optimizer.state_dict())
            for optimizer in actor_optimizers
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
        prefix="sage_cross_manager_recovery_"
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
        "event_id": "DRIFT-CROSS-MANAGER-0001",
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
        reason="Cross-manager recovery regression test",
    )

    return (
        initial_version,
        candidate_version,
        request["request_id"],
    )


# ============================================================
# 6. SCENARIO 1
# FAILURE BEFORE CONTINUAL-LEARNING STATE CHANGE
# ============================================================

def run_failure_before_cl_state_change():

    print("\nSCENARIO 1: FAILURE BEFORE CL STATE CHANGE")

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

        trainer_before = capture_trainer_state(trainer)

        metadata_before = (
            policy_manager._snapshot_metadata()
        )

        cl_before = (
            continual_manager._snapshot_promotion_state()
        )

        original_promote = continual_manager.promote_policy

        def injected_failure(request_id):

            raise OSError(
                "Injected failure before continual-learning promotion"
            )

        continual_manager.promote_policy = injected_failure

        try:

            controller.promote_candidate()

            raise AssertionError(
                "Expected injected promotion failure"
            )

        except OSError as error:

            print("[PASS] Injected failure observed:", error)

        finally:

            continual_manager.promote_policy = original_promote

        assert_nested_equal(
            trainer_before,
            capture_trainer_state(trainer),
        )

        print("[PASS] Trainer weights and optimizer states restored")

        assert_nested_equal(
            metadata_before,
            policy_manager._snapshot_metadata(),
        )

        print("[PASS] Policy metadata restored")

        assert_nested_equal(
            cl_before,
            continual_manager._snapshot_promotion_state(),
        )

        print("[PASS] Continual-learning state restored")

        assert policy_manager.active_version == initial_version

        assert policy_manager.candidate_version == candidate_version

        print("[PASS] Active and candidate version pointers restored")

        assert controller.has_candidate()

        assert controller.candidate_version == candidate_version

        print("[PASS] Controller retained candidate state")

        assert controller._recovery_required is False

        assert policy_manager._recovery_required is False

        print("[PASS] No unnecessary recovery-required flag")

        print("[RESULT] SCENARIO 1 PASSED")

    finally:

        shutil.rmtree(temp_dir, ignore_errors=True)


# ============================================================
# 7. SCENARIO 2
# FAILURE AFTER CONTINUAL-LEARNING STATE CHANGE
# ============================================================

def run_failure_after_cl_state_change():

    print("\nSCENARIO 2: FAILURE AFTER CL STATE CHANGE")

    (
        temp_dir,
        trainer,
        policy_manager,
        continual_manager,
        controller,
    ) = create_test_environment()

    original_deepcopy = clm_module.deepcopy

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

        trainer_before = capture_trainer_state(trainer)

        metadata_before = (
            policy_manager._snapshot_metadata()
        )

        cl_before = (
            continual_manager._snapshot_promotion_state()
        )

        injection = {
            "raised": False,
        }

        def injected_deepcopy(value):

            if not injection["raised"]:

                injection["raised"] = True

                raise OSError(
                    "Injected one-time failure after CL state mutation"
                )

            return original_deepcopy(value)

        clm_module.deepcopy = injected_deepcopy

        try:

            controller.promote_candidate()

            raise AssertionError(
                "Expected injected promotion failure"
            )

        except OSError as error:

            print("[PASS] Injected failure observed:", error)

        finally:

            clm_module.deepcopy = original_deepcopy

        assert injection["raised"]

        print("[PASS] Failure injection occurred")

        assert_nested_equal(
            trainer_before,
            capture_trainer_state(trainer),
        )

        print("[PASS] Trainer weights and optimizer states restored")

        assert_nested_equal(
            metadata_before,
            policy_manager._snapshot_metadata(),
        )

        print("[PASS] Policy metadata restored")

        assert_nested_equal(
            cl_before,
            continual_manager._snapshot_promotion_state(),
        )

        print("[PASS] Continual-learning state restored")

        assert policy_manager.active_version == initial_version

        assert policy_manager.candidate_version == candidate_version

        print("[PASS] Active and candidate version pointers restored")

        assert controller.has_candidate()

        assert controller.candidate_version == candidate_version

        print("[PASS] Controller retained candidate state")

        assert controller._recovery_required is False

        assert policy_manager._recovery_required is False

        print("[PASS] Recovery flags remain clear")

        print("[RESULT] SCENARIO 2 PASSED")

    finally:

        clm_module.deepcopy = original_deepcopy

        shutil.rmtree(temp_dir, ignore_errors=True)


# ============================================================
# 8. SCENARIO 3
# SUCCESSFUL PROMOTION
# ============================================================

def run_successful_promotion():

    print("\nSCENARIO 3: SUCCESSFUL PROMOTION")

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

        result = controller.promote_candidate()

        assert result["status"] == "PROMOTED"

        assert result["candidate_version"] == candidate_version

        print("[PASS] Promotion returned successful result")

        assert policy_manager.active_version == candidate_version

        assert policy_manager.candidate_version is None

        print("[PASS] Policy manager activated candidate")

        request = continual_manager._find_request(request_id)

        assert request["status"] == "PROMOTION_RECORDED"

        print("[PASS] Continual-learning request promoted")

        assert len(continual_manager.policy_history) == 1

        print("[PASS] Continual-learning policy history updated")

        assert not controller.has_candidate()

        print("[PASS] Controller candidate state cleared")

        assert controller._recovery_required is False

        assert policy_manager._recovery_required is False

        print("[PASS] Managers remain healthy")

        print("[RESULT] SCENARIO 3 PASSED")

    finally:

        shutil.rmtree(temp_dir, ignore_errors=True)


# ============================================================
# 9. MAIN TEST EXECUTION
# ============================================================

if __name__ == "__main__":

    run_failure_before_cl_state_change()

    run_failure_after_cl_state_change()

    run_successful_promotion()

    print("\nALL CROSS-MANAGER RECOVERY TESTS COMPLETED")
