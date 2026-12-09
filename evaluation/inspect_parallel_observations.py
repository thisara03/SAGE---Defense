
from pprint import pprint

from environment.cyborg_setup import create_cyborg_environment
from CybORG.Simulator.Actions import Sleep


def main():
    env = create_cyborg_environment(steps=5, seed=42)
    env.reset(seed=42)

    controller = env.environment_controller

    blue_agents = [
        f"blue_agent_{i}" for i in range(5)
    ]

    for step in range(1, 3):

        observations, rewards, dones, infos = (
            env.parallel_step(
                actions={
                    agent: Sleep()
                    for agent in blue_agents
                }
            )
        )

        print(f"\n========== STEP {step} ==========")

        # Inspect one Blue observation
        blue_obs = observations.get("blue_agent_0")

        print("\nBLUE OBSERVATION TYPE:")
        print(type(blue_obs).__name__)

        print("\nBLUE OBSERVATION KEYS:")
        print(list(blue_obs.keys())[:15])

        # Inspect Red observations for this step
        red_obs_set = controller.observation["red_agent_0"]

        print("\nRED OBSERVATION COUNT:")
        print(len(red_obs_set.observations))

        print("\nRED OBSERVATIONS:")

        for index, obs in enumerate(
            red_obs_set.observations
        ):
            print(f"\nRed observation {index + 1}")

            print("SUCCESS:", obs.data.get("success"))

            action = obs.data.get("action")

            print(
                "ACTION:",
                type(action).__name__
                if action is not None
                else None
            )


if __name__ == "__main__":
    main()
