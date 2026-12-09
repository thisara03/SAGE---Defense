
from CybORG.Simulator.Actions import Sleep
from environment.cyborg_setup import create_cyborg_environment


def main():
    env = create_cyborg_environment(steps=30, seed=42)
    env.reset(seed=42)

    controller = env.environment_controller
    blue_agents = [f"blue_agent_{i}" for i in range(5)]
    red_agents = [f"red_agent_{i}" for i in range(6)]

    inspected = set()

    for step in range(30):
        env.parallel_step(
            actions={agent: Sleep() for agent in blue_agents}
        )

        for agent in red_agents:
            for obs in controller.observation[agent].observations:
                action = obs.data.get("action")

                if action is None:
                    continue

                action_name = type(action).__name__

                if action_name in ("Sleep", "RedSessionCheck"):
                    continue

                if action_name in inspected:
                    continue

                inspected.add(action_name)

                print("\nSTEP:", step + 1)
                print("RED AGENT:", agent)
                print("ACTION:", action_name)
                print("SUCCESS:", obs.data.get("success"))
                print("ACTION ATTRIBUTES:")

                print(vars(action))

                print("OBSERVATION KEYS:")
                print(list(obs.data.keys()))


if __name__ == "__main__":
    main()
