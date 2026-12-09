
from continual_learning.continual_learning_manager import ContinualLearningManager

AGENT_NAMES = [
    "blue_agent_0",
    "blue_agent_1",
    "blue_agent_2",
    "blue_agent_3",
    "blue_agent_4"
]

manager = ContinualLearningManager(
    replay_capacity=100,
    historical_ratio=0.5,
    seed=42
)

# Give every agent 2 historical and 1 recent experience
for agent_name in AGENT_NAMES:

    # Add and consolidate 2 experiences for this agent
    for i in range(2):
        experience = {
            "agent_name": agent_name,
            "observation": [0.1, 0.2, 0.3],
            "action": 0,
            "reward": 1.0,
            "next_observation": [0.2, 0.3, 0.4],
            "done": False
        }

        manager.add_experience(experience)

    manager.consolidate_experiences(count=2)

    # Add one more experience, which remains recent
    recent_experience = {
        "agent_name": agent_name,
        "observation": [0.4, 0.5, 0.6],
        "action": 1,
        "reward": 0.5,
        "next_observation": [0.5, 0.6, 0.7],
        "done": False
    }

    manager.add_experience(recent_experience)


print("\nREPLAY STATISTICS")
print(manager.get_replay_statistics())

print("\nHISTORICAL AGENT SAMPLING TEST")

for agent_name in AGENT_NAMES:

    batch = manager.sample_historical_agent_batch(
        agent_name=agent_name,
        batch_size=2
    )

    assert len(batch) == 2, (
        f"{agent_name}: Expected 2 historical experiences"
    )

    for item in batch:
        assert item["buffer_type"] == "HISTORICAL"
        assert item["data"]["agent_name"] == agent_name

    print(
        f"PASS: {agent_name} received "
        f"{len(batch)} of its own historical experiences"
    )


# Verify that recent experiences remain separate
statistics = manager.get_replay_statistics()

assert statistics["historical_count"] == 10
assert statistics["recent_count"] == 5

print("\nPASS: Recent experiences were not included.")
print("ALL HISTORICAL AGENT SAMPLING TESTS PASSED.")
