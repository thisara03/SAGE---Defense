from CybORG import CybORG

from CybORG.Simulator.Scenarios.EnterpriseScenarioGenerator import (
    EnterpriseScenarioGenerator
)

from CybORG.Agents.SimpleAgents.EnterpriseGreenAgent import (
    EnterpriseGreenAgent
)

from CybORG.Agents.SimpleAgents.FiniteStateRedAgent import (
    FiniteStateRedAgent
)

from agents.sage_blue_agent import SAGEBlueAgent


BLUE_AGENT_NAMES = [
    "blue_agent_0",
    "blue_agent_1",
    "blue_agent_2",
    "blue_agent_3",
    "blue_agent_4"
]


def create_cyborg_environment(steps=100, seed=42):

    scenario_generator = EnterpriseScenarioGenerator(
        blue_agent_class=SAGEBlueAgent,
        red_agent_class=FiniteStateRedAgent,
        green_agent_class=EnterpriseGreenAgent,
        steps=steps
    )

    cyborg = CybORG(
        scenario_generator=scenario_generator,
        seed=seed
    )

    return cyborg


def get_blue_agent_names():
    return BLUE_AGENT_NAMES.copy()