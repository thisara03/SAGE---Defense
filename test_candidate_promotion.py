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


def copy_actor_parameters(trainer):
    return {
        name: {
            key: value.detach().clone()
            for key, value in actor.state_dict().items()
        }
        for name, actor in trainer.actors.items()
    }


def verify_actor_parameters(trainer, expected):
    for name, actor in trainer.actors.items():
        for key, value in actor.state_dict().items():
            assert torch.equal(
                value,
                expected[name][key],
            ), f"Actor parameters do not match for {name}: {key}"


def run_tests():
    print("\n==============================================")
    print(" SAGE-DEFENCE CANDIDATE PROMOTION TEST")
    print("==============================================\n")

    temporary_directory = tempfile.mkdtemp(
        prefix="sage_promotion_test_"
    )

    try:
        # 1. Initialise components and the active policy.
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
        initial_version = policy_manager.get_active_version()

        assert initial_version is not None
        original_active_parameters = copy_actor_parameters(active_trainer)

        print("[PASS] Initial active policy checkpoint created")

        # 2. Register a drift event and create a candidate.
        drift_event = {
            "event_id": "DRIFT-PROMOTION-0001",
            "stream_id": "blue_team_episode_reward",
            "timestamp": "2026-12-02T00:00:00+00:00",
            "detector": "ADWIN",
        }

        drift_result = continual_manager.handle_drift_event(drift_event)
        assert drift_result["accepted"] is True

        adaptation_request = drift_result["adaptation_request"]
        candidate_result = controller.create_candidate(adaptation_request)

        assert candidate_result["status"] == "CANDIDATE_CREATED"
        assert controller.has_candidate() is True

        candidate_version = controller.candidate_version
        assert candidate_version != initial_version

        print("[PASS] Candidate policy created")

        # 3. Change candidate weights so the test can verify that
        #    promotion actually loads candidate weights into the active trainer.
        with torch.no_grad():
            for actor in controller.candidate_trainer.actors.values():
                for parameter in actor.parameters():
                    parameter.add_(0.01)

        expected_candidate_parameters = copy_actor_parameters(
            controller.candidate_trainer
        )

        # Save the changed candidate weights into its checkpoint.
        policy_manager.refresh_candidate_checkpoint(
            controller.candidate_trainer,
            candidate_version,
        )

        # Confirm the active policy was not changed by candidate preparation.
        verify_actor_parameters(
            active_trainer,
            original_active_parameters,
        )

        print("[PASS] Candidate weights changed independently")
        print("[PASS] Active policy unchanged before promotion")

        # 4. Record an approved evaluation.
        #    These metrics are test fixtures; this test does not implement
        #    or validate the research evaluation thresholds.
        evaluation = controller.record_candidate_evaluation(
            metrics={
                "attack_success_rate": 0.10,
                "unsafe_action_rate": 0.00,
                "availability": 1.00,
            },
            approved=True,
            reason="Approved by promotion lifecycle test",
        )

        assert evaluation["approved"] is True

        print("[PASS] Candidate evaluation approval recorded")

        # 5. Promote the candidate.
        promotion_result = controller.promote_candidate()

        assert promotion_result["status"] == "PROMOTED"
        assert promotion_result["candidate_version"] == candidate_version
        assert isinstance(promotion_result["candidate_version"], str)

        print("[PASS] Candidate promoted")
        print("[PASS] Promotion result contains the version ID string")

        # 6. Confirm the policy manager points to the promoted version.
        assert policy_manager.get_active_version() == candidate_version

        print("[PASS] Promoted candidate is now the active version")

        # 7. Confirm candidate weights were loaded into the active trainer.
        verify_actor_parameters(
            active_trainer,
            expected_candidate_parameters,
        )

        print("[PASS] Candidate weights loaded into active trainer")

        # 8. Confirm controller candidate state was cleared.
        assert controller.has_candidate() is False
        assert controller.candidate_trainer is None
        assert controller.candidate_version is None
        assert controller.adaptation_request_id is None
        assert controller.candidate_evaluation is None

        print("[PASS] Candidate controller state cleared")

        print("\n==============================================")
        print(" ALL CANDIDATE PROMOTION TESTS PASSED")
        print("==============================================\n")

    finally:
        shutil.rmtree(
            temporary_directory,
            ignore_errors=True,
        )


if __name__ == "__main__":
    run_tests()
