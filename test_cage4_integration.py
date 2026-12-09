from agents.sage_blue_agent import SAGEBlueAgent

from CybORG import CybORG
from CybORG.Simulator.Scenarios.EnterpriseScenarioGenerator import (
    EnterpriseScenarioGenerator
)


# Initialize CAGE4 with SAGE Blue agents
scenario = EnterpriseScenarioGenerator(
    blue_agent_class=SAGEBlueAgent,
    steps=10
)

env = CybORG(
    scenario_generator=scenario,
    seed=42
)

print("CAGE4 environment initialized!")

# Collect initial observations
observations, rewards, dones, infos = env.parallel_step()

print("\nInitial observations received.")

# Ask each Blue agent for an action
blue_actions = {}

for agent_name in env.get_agent_ids():

    if agent_name.startswith("blue_agent_"):

        observation = observations[agent_name]

        action_space = env.get_action_space(agent_name)

        action = env.environment_controller.agent_interfaces[
            agent_name
        ].agent.get_action(observation, action_space)

        blue_actions[agent_name] = action

        print(f"{agent_name}: {type(action).__name__}")

# Execute one simulation step
observations, rewards, dones, infos = env.parallel_step(
    actions=blue_actions
)

print("\nSimulation step executed successfully!")

print("\nBlue agent rewards:")

for agent_name, reward in rewards.items():
    if agent_name.startswith("blue_agent_"):
        print(agent_name, reward)