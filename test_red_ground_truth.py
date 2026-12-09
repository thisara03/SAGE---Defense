
from CybORG.Simulator.Actions import Sleep
from environment.cyborg_setup import create_cyborg_environment


def main():
    env = create_cyborg_environment(steps=30, seed=42)
    env.reset(seed=42)

    controller = env.environment_controller
    blue_agents = [f"blue_agent_{i}" for i in range(5)]
    red_agents = [f"red_agent_{i}" for i in range(6)]

    print("STEP | RED AGENT | ACTION | SUCCESS")
    print("-" * 65)

    for step in range(30):
        blue_actions = {
            agent: Sleep() for agent in blue_agents
        }

        env.parallel_step(actions=blue_actions)

        for agent in red_agents:
            observation_set = controller.observation[agent]

            for obs in observation_set.observations:
                action = obs.data.get("action")
                success = obs.data.get("success")

                action_name = (
                    type(action).__name__
                    if action is not None
                    else "UNKNOWN"
                )

                print(
                    step + 1,
                    agent,
                    action_name,
                    success
                )


if __name__ == "__main__":
    main()
