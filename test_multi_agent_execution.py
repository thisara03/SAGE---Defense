
from CybORG import CybORG
from CybORG.Simulator.Scenarios.EnterpriseScenarioGenerator import (
    EnterpriseScenarioGenerator,
)

from agents.sage_blue_agent import SAGEBlueAgent
from environment.action_decoder import ActionDecoder


def main():

    print("\n--- SAGE-Defence Multi-Agent Test ---")

    # Create the CAGE4 enterprise scenario
    scenario = EnterpriseScenarioGenerator(
        blue_agent_class=SAGEBlueAgent,
        steps=10,
    )

    env = CybORG(
        scenario_generator=scenario,
        seed=42,
    )

    decoder = ActionDecoder()

    # Define the five Blue agents
    blue_agents = [
        f"blue_agent_{i}"
        for i in range(5)
    ]

    blue_actions = {}

    requested_action = "ANALYSE"

    print("\n--- Decoding Actions ---")

    # Decode one action for each Blue agent
    for agent_name in blue_agents:

        observation = env.get_observation(agent_name)
        action_space = env.get_action_space(agent_name)

        action, executed_name = decoder.decode(
            requested_action,
            observation,
            action_space,
        )

        # Store the actual action object, not the returned tuple
        blue_actions[agent_name] = action

        print(f"\nAgent: {agent_name}")
        print("Requested action:", requested_action)
        print("Executed action:", executed_name)
        print("Action object:", type(action).__name__)

        if executed_name != requested_action:
            print(
                "WARNING: Requested action was not executed. "
                "The decoder returned its safe fallback."
            )

    # Execute all five Blue agents together
    print("\n--- Executing All Five Blue Agents ---")

    observations, rewards, dones, infos = env.parallel_step(
        actions=blue_actions
    )

    # Display execution results
    print("\n--- Execution Results ---")

    for agent_name in blue_agents:

        print(f"\nAgent: {agent_name}")
        print("Reward:", rewards.get(agent_name))
        print("Done:", dones.get(agent_name))
        print(
            "Submitted action:",
            type(blue_actions[agent_name]).__name__,
        )

    print("\nMulti-agent simulation step completed.")


if __name__ == "__main__":
    main()
