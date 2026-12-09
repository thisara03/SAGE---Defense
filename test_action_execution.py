
from CybORG import CybORG
from CybORG.Simulator.Scenarios.EnterpriseScenarioGenerator import (
    EnterpriseScenarioGenerator,
)

from agents.sage_blue_agent import SAGEBlueAgent
from environment.action_decoder import ActionDecoder


def main():

    print("\n--- SAGE-Defence Single-Agent Test ---")

    scenario = EnterpriseScenarioGenerator(
        blue_agent_class=SAGEBlueAgent,
        steps=10,
    )

    env = CybORG(
        scenario_generator=scenario,
        seed=42,
    )

    decoder = ActionDecoder()

    agent_name = "blue_agent_0"

    observation = env.get_observation(agent_name)
    action_space = env.get_action_space(agent_name)

    requested_action = "ANALYSE"

    # IMPORTANT: Unpack both returned values
    action, executed_name = decoder.decode(
        requested_action,
        observation,
        action_space,
    )

    print("\n--- Action Information ---")
    print("Agent:", agent_name)
    print("Requested action:", requested_action)
    print("Executed action:", executed_name)
    print("Action object:", type(action).__name__)

    # Submit the actual action object
    observations, rewards, dones, infos = env.parallel_step(
        actions={
            agent_name: action
        }
    )

    print("\n--- Execution Results ---")
    print("Simulation step completed")
    print("Reward:", rewards.get(agent_name))
    print("Done:", dones.get(agent_name))
    print("Action type:", type(action).__name__)


if __name__ == "__main__":
    main()
