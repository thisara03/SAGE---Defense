
from CybORG import CybORG
from CybORG.Simulator.Scenarios.EnterpriseScenarioGenerator import (
    EnterpriseScenarioGenerator,
)

from agents.sage_blue_agent import SAGEBlueAgent
from environment.action_decoder import ActionDecoder
from safety.action_validator import ActionValidator


BLUE_AGENTS = [
    f"blue_agent_{i}"
    for i in range(5)
]

SAFE_ACTIONS = [
    "SLEEP",
    "MONITOR",
    "ANALYSE",
]


def create_environment():

    scenario = EnterpriseScenarioGenerator(
        blue_agent_class=SAGEBlueAgent,
        steps=20,
    )

    return CybORG(
        scenario_generator=scenario,
        seed=42,
    )


def test_safe_actions():

    decoder = ActionDecoder()
    validator = ActionValidator()

    total_tests = 0
    passed_tests = 0

    print("\n===================================")
    print(" SAGE-DEFENCE SAFE ACTION TEST")
    print("===================================")

    for requested_action in SAFE_ACTIONS:

        print(f"\nTesting action: {requested_action}")

        # Fresh environment for each action
        env = create_environment()

        for agent_name in BLUE_AGENTS:

            total_tests += 1

            observation = env.get_observation(agent_name)
            action_space = env.get_action_space(agent_name)

            approved, reason = validator.validate(
                requested_action,
                agent_name,
                action_space,
            )

            action, executed_name = decoder.decode(
                requested_action,
                observation,
                action_space,
            )

            print(f"\nAgent: {agent_name}")
            print("Safety approved:", approved)
            print("Validation reason:", reason)
            print("Requested:", requested_action)
            print("Executed:", executed_name)
            print("Action object:", type(action).__name__)

            if approved and executed_name == requested_action:
                passed_tests += 1
                print("Result: PASS")
            else:
                print("Result: FAIL")

        

    print("\n===================================")
    print(" FINAL RESULTS")
    print("===================================")

    print("Total tests:", total_tests)
    print("Passed:", passed_tests)
    print("Failed:", total_tests - passed_tests)

    if passed_tests == total_tests:
        print("\nALL SAFE ACTION TESTS PASSED")
    else:
        print("\nSOME SAFE ACTION TESTS FAILED")


if __name__ == "__main__":
    test_safe_actions()
