import torch
import pytest

from mappo.rollout_buffer_v2 import DecisionRolloutBuffer, EnvironmentStepBuffer
from mappo.trainer_v2 import MAPPOTrainerV2


def test_semimarkov_gae_uses_duration_discount():
    trainer = MAPPOTrainerV2.__new__(MAPPOTrainerV2)
    trainer.gamma = 0.99
    trainer.gae_lambda = 0.95

    advantages, returns = trainer.calculate_semimarkov_gae(
        rewards=torch.tensor([2.0]),
        durations=torch.tensor([2]),
        dones=torch.tensor([0.0]),
        values=torch.tensor([0.5]),
        next_values=torch.tensor([1.0]),
    )

    expected = 2.0 + (0.99 ** 2) * 1.0 - 0.5
    assert torch.isclose(advantages[0], torch.tensor(expected), atol=1e-6)
    assert torch.isclose(returns[0], torch.tensor(expected + 0.5), atol=1e-6)


def test_semimarkov_gae_blocks_bootstrap_on_terminal():
    trainer = MAPPOTrainerV2.__new__(MAPPOTrainerV2)
    trainer.gamma = 0.99
    trainer.gae_lambda = 0.95

    advantages, _ = trainer.calculate_semimarkov_gae(
        rewards=[1.5], durations=[3], dones=[1.0],
        values=[0.25], next_values=[100.0],
    )
    assert torch.isclose(advantages[0], torch.tensor(1.25), atol=1e-6)


def test_decision_buffer_stores_only_accepted_decisions():
    buffer = DecisionRolloutBuffer("blue_agent_0")
    with pytest.raises(ValueError, match="accepted"):
        buffer.add(
            observation=[0.0] * 16,
            global_state=[0.0] * 80,
            action=0,
            log_prob=0.0,
            action_mask=[True] + [False] * 7,
            reward=0.0,
            duration=1,
            next_observation=[0.0] * 16,
            next_global_state=[0.0] * 80,
            done=False,
            accepted=False,
        )


def test_decision_buffer_preserves_duration_and_execution_status():
    buffer = DecisionRolloutBuffer("blue_agent_0")
    buffer.add(
        observation=[0.0] * 16,
        global_state=[0.0] * 80,
        action=0,
        log_prob=-0.1,
        action_mask=[True] + [False] * 7,
        reward=1.25,
        duration=2,
        next_observation=[0.1] * 16,
        next_global_state=[0.1] * 80,
        done=False,
        action_probs=[1.0] + [0.0] * 7,
        accepted=True,
        executed=True,
        execution_status="EXECUTED",
    )

    record = buffer.get_batch()[0]
    assert len(buffer) == 1
    assert record["duration"] == 2
    assert record["execution_status"] == "EXECUTED"
    assert record["accepted"] is True


def test_environment_buffer_keeps_one_record_per_environment_tick():
    buffer = EnvironmentStepBuffer()
    buffer.add([0.0] * 80, 1.0, [0.1] * 80, False, step_index=0)
    buffer.add([0.1] * 80, 2.0, [0.2] * 80, True, step_index=1)

    batch = buffer.get_batch()
    assert len(buffer) == 2
    assert batch["global_states"].shape == (2, 80)
    assert batch["next_global_states"].shape == (2, 80)
    assert batch["rewards"].tolist() == [1.0, 2.0]
    assert batch["dones"].tolist() == [0.0, 1.0]