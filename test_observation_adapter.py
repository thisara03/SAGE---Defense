from CybORG import CybORG
from CybORG.Simulator.Scenarios.EnterpriseScenarioGenerator import (
    EnterpriseScenarioGenerator
)

from agents.sage_blue_agent import SAGEBlueAgent
from environment.observation_adapter import ObservationAdapter


scenario = EnterpriseScenarioGenerator(
    blue_agent_class=SAGEBlueAgent,
    steps=10
)

env = CybORG(
    scenario_generator=scenario,
    seed=42
)

result = env.reset(agent="blue_agent_0")
observation = result.observation

adapter = ObservationAdapter()
features = adapter.extract_features(observation)

print("\nSAGE-Defence Observation Adapter Test")
print("-------------------------------------")

for name, value in zip(adapter.FEATURE_NAMES, features):
    print(f"{name}: {value}")

print("\nFeature vector:", features)
print("Vector shape:", features.shape)
print("Data type:", features.dtype)
