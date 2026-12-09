from mappo.environment_runner import CAGE4MAPPOEnvironmentRunner

rewards = {
    "blue_agent_0": {"BlueRewardMachine": -5, "action_cost": 0},
    "blue_agent_1": {"BlueRewardMachine": -5, "action_cost": 0},
    "blue_agent_2": {"BlueRewardMachine": -5, "action_cost": 0},
    "blue_agent_3": {"BlueRewardMachine": -5, "action_cost": 0},
    "blue_agent_4": {"BlueRewardMachine": -5, "action_cost": 0},
}

result = CAGE4MAPPOEnvironmentRunner.extract_team_reward(rewards)

print("Expected reward: -5")
print("Actual reward:", result)

assert result == -5.0

print("PASS: Team reward aggregation is correct.")