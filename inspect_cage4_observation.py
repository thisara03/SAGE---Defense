from agents.sage_blue_agent import SAGEBlueAgent

from CybORG import CybORG
from CybORG.Simulator.Scenarios.EnterpriseScenarioGenerator import (
    EnterpriseScenarioGenerator
)

scenario = EnterpriseScenarioGenerator(
    blue_agent_class=SAGEBlueAgent,
    steps=10
)

env = CybORG(
    scenario_generator=scenario,
    seed=42
)

agent_name = "blue_agent_0"

# Get the initial observation for this Blue agent
result = env.reset(agent=agent_name)

observation = result.observation
action_space = result.action_space

print("\n===== INITIAL BLUE AGENT OBSERVATION =====")

print("\nObservation type:")
print(type(observation))

print("\nObservation:")
print(observation)

print("\nObservation keys:")
if isinstance(observation, dict):
    print(list(observation.keys()))

print("\n===== INITIAL ACTION SPACE =====")
print(action_space)

print("\n===== INSPECTION COMPLETE =====")