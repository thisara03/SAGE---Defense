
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


def copy_trainer_parameters(trainer):
    state = {
        "actors": {
            name: {
                key: value.detach().clone()
                for key, value in actor.state_dict().items()
            }
            for name, actor in trainer.actors.items()
        },
        "critic": {
            key: value.detach().clone()
            for key, value in trainer.critic.state_dict().items()
        },
    }

    return state


def trainer_parameters_match(trainer, expected):
    for name, actor in trainer.actors.items():
        for key, value in actor.state_dict().items():
            if not torch.equal(
                value,
                expected["actors"][name][key],
            ):
                return False

    for key, value in trainer.critic.state_dict().items():
        if not torch.equal(
            value,
            expected["critic"][key],
        ):
            return False

    return True


def prepare_candidate(controller, continual_manager, policy_manager):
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

    assert drift_result["accepted"] is True

    request = drift_result["adaptation_request"]

    candidate_result = controller.create_candidate(request)

    assert candidate_result["status"] == "CANDIDATE_CREATED"

    candidate_version = controller.candidate_version

    # Make candidate weights different from active weights.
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
        reason="Cross-manager failure-injection test",
    )

    assert policy_manager.get_active_version() == initial_version
    assert policy_manager.candidate_version == candidate_version
    assert controller.has_candidate() is True

    return initial_version, candidate_version, request["request_id"]


def run_scenario(scenario_name):
    print("\n" + "=" * 65)
    print(f" SCENARIO: {scenario_name}")
    print("=" * 65)

    temporary_directory = tempfile.mkdtemp(
        prefix="sage_cross_manager_test_"
    )

    original_deepcopy = clm_module.deepcopy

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

        initial_version, candidate_version, request_id = (
            prepare_candidate(
                controller,
                continual_manager,
                policy_manager,
            )
        )

        original_active_state = copy_trainer_parameters(
            active_trainer
        )

        candidate_reference = controller.candidate_trainer

        # Inject failure into the second manager.
        if scenario_name == "FAIL_BEFORE_STATE_CHANGE":

            def injected_failure(request_id):
                raise OSError(
                    "Injected failure before continual-learning promotion"
                )

            continual_manager.promote_policy = injected_failure

        elif scenario_name == "FAIL_AFTER_STATE_CHANGE":

            def injected_deepcopy(value):
                raise OSError(
                    "Injected failure while returning promotion record"
                )

            clm_module.deepcopy = injected_deepcopy

        else:
            raise ValueError("Unknown test scenario")

        failure_observed = False

        try:
            controller.promote_candidate()

        except OSError as error:
            failure_observed = True
            print(f"[PASS] Injected failure observed: {error}")

        finally:
            # Restore deepcopy before inspecting manager state.
            clm_module.deepcopy = original_deepcopy

        assert failure_observed, (
            "Expected injected promotion failure was not raised"
        )

        # --------------------------------------------------
        # Inspect policy manager state
        # --------------------------------------------------

        active_version_after = policy_manager.get_active_version()

        policy_candidate_after = policy_manager.candidate_version

        active_policy_promoted = (
            active_version_after == candidate_version
        )

        print(
            "[OBSERVATION] Policy manager active version:",
            active_version_after,
        )

        print(
            "[OBSERVATION] Policy manager candidate version:",
            policy_candidate_after,
        )

        # --------------------------------------------------
        # Inspect active trainer state
        # --------------------------------------------------

        active_weights_changed = not trainer_parameters_match(
            active_trainer,
            original_active_state,
        )

        print(
            "[OBSERVATION] Active trainer contains candidate weights:",
            active_weights_changed,
        )

        # --------------------------------------------------
        # Inspect continual-learning manager state
        # --------------------------------------------------

        request = continual_manager._find_request(request_id)

        request_status = request["status"]
        promotion_status = request["promotion_status"]

        history = continual_manager.get_policy_history()

        print(
            "[OBSERVATION] Adaptation request status:",
            request_status,
        )

        print(
            "[OBSERVATION] Promotion status:",
            promotion_status,
        )

        print(
            "[OBSERVATION] Policy history entries:",
            len(history),
        )

        # --------------------------------------------------
        # Inspect controller state
        # --------------------------------------------------

        controller_candidate_retained = (
            controller.has_candidate()
            and controller.candidate_trainer is candidate_reference
            and controller.candidate_version == candidate_version
            and controller.adaptation_request_id == request_id
            and controller.candidate_evaluation is not None
        )

        print(
            "[OBSERVATION] Controller retained candidate state:",
            controller_candidate_retained,
        )

        # --------------------------------------------------
        # Report transaction consistency
        # --------------------------------------------------

        assert active_policy_promoted, (
            "Expected policy manager promotion to remain committed "
            "after the injected second-manager failure."
        )

        assert active_weights_changed, (
            "Expected active trainer to contain candidate weights."
        )

        assert controller_candidate_retained, (
            "Expected controller to retain candidate state after failure."
        )

        if scenario_name == "FAIL_BEFORE_STATE_CHANGE":
            assert request_status == "READY_FOR_PROMOTION"
            assert promotion_status == "NOT_PROMOTED"
            assert len(history) == 0

            print(
                "[CONFIRMED] Policy manager committed promotion, "
                "but continual-learning manager did not."
            )

        elif scenario_name == "FAIL_AFTER_STATE_CHANGE":
            assert request_status == "PROMOTION_RECORDED"
            assert promotion_status == "PROMOTION_RECORDED"
            assert len(history) == 1

            print(
                "[CONFIRMED] Continual-learning history and request "
                "were modified before the injected failure."
            )

        print(
            "[RESULT] Scenario completed: cross-manager partial "
            "commit reproduced."
        )

    finally:
        clm_module.deepcopy = original_deepcopy

        shutil.rmtree(
            temporary_directory,
            ignore_errors=True,
        )


def run_tests():
    print("\n" + "=" * 65)
    print(" SAGE-DEFENCE CROSS-MANAGER TRANSACTION AUDIT")
    print("=" * 65)

    run_scenario("FAIL_BEFORE_STATE_CHANGE")
    run_scenario("FAIL_AFTER_STATE_CHANGE")

    print("\n" + "=" * 65)
    print(" CROSS-MANAGER FAILURE-INJECTION TESTS COMPLETED")
    print("=" * 65)


if __name__ == "__main__":
    run_tests()
