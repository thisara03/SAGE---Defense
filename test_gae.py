import torch
from mappo.trainer import MAPPOTrainer


def test_natural_termination():
    trainer = MAPPOTrainer(
        actors={},
        critic=torch.nn.Linear(1, 1),
        gamma=0.99,
        gae_lambda=0.95
    )

    rewards = torch.tensor([1.0, 2.0])
    dones = torch.tensor([0.0, 1.0])
    values = torch.tensor([0.5, 0.5])
    next_value = torch.tensor(0.0)

    advantages, returns = trainer.calculate_gae(
        rewards, dones, values, next_value
    )

    expected_last_advantage = 2.0 - 0.5

    assert torch.isclose(
        advantages[-1],
        torch.tensor(expected_last_advantage)
    )

    print("[PASS] Natural termination: no final-state bootstrapping")
    print("Advantages:", advantages.tolist())
    print("Returns:", returns.tolist())


def test_time_limit_truncation():
    trainer = MAPPOTrainer(
        actors={},
        critic=torch.nn.Linear(1, 1),
        gamma=0.99,
        gae_lambda=0.95
    )

    rewards = torch.tensor([1.0, 2.0])
    dones = torch.tensor([0.0, 0.0])
    values = torch.tensor([0.5, 0.5])
    next_value = torch.tensor(3.0)

    advantages, returns = trainer.calculate_gae(
        rewards, dones, values, next_value
    )

    expected_last_advantage = 2.0 + 0.99 * 3.0 - 0.5

    assert torch.isclose(
        advantages[-1],
        torch.tensor(expected_last_advantage)
    )

    print("[PASS] Time-limit truncation: final-state bootstrapping applied")
    print("Advantages:", advantages.tolist())
    print("Returns:", returns.tolist())


if __name__ == "__main__":
    test_natural_termination()
    test_time_limit_truncation()

    print("\nALL GAE TESTS PASSED")