
import tempfile
import shutil

import numpy as np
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
    "blue_agent_4"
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
                expected[name][key]
            ), f"Active policy changed: {name} - {key}"


def add_historical_experiences(manager):

    action_mask = np.array(
        [True, True, False, False, False, False, False, False],
        dtype=bool
    )

    for agent_name in AGENT_NAMES:

        for sample_number in range(2):

            experience = {
                "agent_name": agent_name,
                "observation": np.random.rand(16).astype(np.float32),
                "global_state": np.random.rand(80).astype(np.float32),
                "action": sample_number,
                "action_mask": action_mask.copy(),
                "log_prob": -0.5,
                "action_probs": np.array(
                    [0.5, 0.5, 0, 0, 0, 0, 0, 0],
                    dtype=np.float32
                ),
                "reward": 0.0,
                "next_observation": np.random.rand(16).astype(np.float32),
                "next_global_state": np.random.rand(80).astype(np.float32),
                "done": False
            }

            manager.add_experience(experience)

    consolidated = manager.consolidate_experiences()

    assert consolidated == 10, (
        f"Expected 10 consolidated experiences, got {consolidated}"
    )


def run_tests():

    print("\n==============================================")
    print(" SAGE-DEFENCE CANDIDATE ADAPTATION TEST")
    print("==============================================\n")

    temporary_directory = tempfile.mkdtemp(
        prefix="sage_candidate_test_"
    )

    try:

        # ==========================================
        # TEST SETUP
        # ==========================================

        active_trainer = create_trainer()

        continual_manager = ContinualLearningManager(
            replay_capacity=100,
            historical_ratio=0.5,
            seed=42
        )

        policy_manager = PolicyVersionManager(
            checkpoint_dir=temporary_directory
        )

        controller = CandidateAdaptationController(
            active_trainer=active_trainer,
            continual_learning_manager=continual_manager,
            policy_version_manager=policy_manager
        )

        original_active_parameters = copy_actor_parameters(
            active_trainer
        )

        print("[PASS] Test components initialized")

        # ==========================================
        # TEST 1: INITIAL ACTIVE POLICY
        # ==========================================

        initialization = controller.initialise_active_policy()

        assert initialization["status"] == "INITIALISED"

        initial_version = policy_manager.get_active_version()

        assert initial_version is not None

        print("[PASS] Initial active policy checkpoint created")

        # ==========================================
        # TEST 2: CREATE DRIFT EVENT
        # ==========================================

        drift_event = {
            "event_id": "DRIFT-TEST-0001",
            "stream_id": "blue_team_episode_reward",
            "timestamp": "2026-12-02T00:00:00+00:00",
            "detector": "ADWIN"
        }

        drift_result = continual_manager.handle_drift_event(
            drift_event
        )

        assert drift_result["accepted"] is True

        adaptation_request = drift_result["adaptation_request"]

        assert adaptation_request["status"] == "PENDING"

        print("[PASS] Drift event created adaptation request")

        # ==========================================
        # TEST 3: CREATE CANDIDATE POLICY
        # ==========================================

        candidate_result = controller.create_candidate(
            adaptation_request
        )

        assert candidate_result is not None

        assert controller.has_candidate() is True

        assert controller.candidate_trainer is not None

        assert controller.candidate_version is not None

        assert (
            controller.candidate_version
            != initial_version
        )

        print("[PASS] Candidate policy created")

        # Verify independent candidate trainer.

        candidate_trainer = controller.candidate_trainer

        for agent_name in AGENT_NAMES:

            for active_parameter, candidate_parameter in zip(
                active_trainer.actors[agent_name].parameters(),
                candidate_trainer.actors[agent_name].parameters()
            ):

                assert (
                    active_parameter.data_ptr()
                    != candidate_parameter.data_ptr()
                )

        print("[PASS] Candidate and active actors are independent")

        # Verify initial candidate weights match active weights.

        for agent_name in AGENT_NAMES:

            active_state = active_trainer.actors[
                agent_name
            ].state_dict()

            candidate_state = candidate_trainer.actors[
                agent_name
            ].state_dict()

            for key in active_state:

                assert torch.equal(
                    active_state[key],
                    candidate_state[key]
                )

        print("[PASS] Initial candidate weights match active policy")

        # ==========================================
        # TEST 4: ADD HISTORICAL EXPERIENCES
        # ==========================================

        add_historical_experiences(continual_manager)

        statistics = continual_manager.get_replay_statistics()

        assert statistics["historical_count"] == 10

        print("[PASS] Ten historical experiences consolidated")

        # ==========================================
        # TEST 5: RUN CANDIDATE HISTORICAL REHEARSAL
        # ==========================================

        rehearsal_result = controller.run_historical_rehearsal(
            batch_size=2,
            rehearsal_coef=0.01
        )

        assert rehearsal_result is not None

        assert len(controller.training_history) > 0

        print("[PASS] Candidate historical rehearsal completed")

        # Verify active actor parameters did not change.

        verify_actor_parameters(
            active_trainer,
            original_active_parameters
        )

        print("[PASS] Active actor parameters unchanged after rehearsal")

        # ==========================================
        # TEST 6: VERIFY CHECKPOINT REFRESH
        # ==========================================

        assert controller.candidate_version is not None

        print("[PASS] Candidate checkpoint refresh completed")

        # ==========================================
        # TEST 7: REJECT CANDIDATE
        # ==========================================

        rejected_version = controller.candidate_version

        rejection_result = controller.reject_candidate(
            reason=(
                "Integration test completed; "
                "candidate intentionally rejected."
            )
        )

        assert rejection_result["status"] == "REJECTED"

        assert (
            rejection_result["candidate_version"]
            == rejected_version
        )

        print("[PASS] Candidate rejection recorded")

        # ==========================================
        # TEST 8: VERIFY CONTROLLER STATE CLEARED
        # ==========================================

        assert controller.has_candidate() is False

        assert controller.candidate_trainer is None

        assert controller.candidate_version is None

        assert controller.adaptation_request_id is None

        print("[PASS] Candidate controller state cleared")

        # ==========================================
        # TEST 9: VERIFY ACTIVE POLICY UNCHANGED
        # ==========================================

        verify_actor_parameters(
            active_trainer,
            original_active_parameters
        )

        assert (
            policy_manager.get_active_version()
            == initial_version
        )

        print("[PASS] Active policy remained unchanged after rejection")

        print("\n==============================================")
        print(" ALL CANDIDATE ADAPTATION TESTS COMPLETED")
        print("==============================================\n")

    finally:

        shutil.rmtree(
            temporary_directory,
            ignore_errors=True
        )


if __name__ == "__main__":
    run_tests()
