
from environment.cyborg_setup import create_cyborg_environment
from environment.action_decoder import ActionDecoder

agents = [
    "blue_agent_0",
    "blue_agent_1",
    "blue_agent_2",
    "blue_agent_3",
    "blue_agent_4"
]

env = create_cyborg_environment(steps=5, seed=42)
env.reset()

decoder = ActionDecoder()

print("\nSTEP-BY-STEP CAGE4 TERMINATION TEST")

for step in range(5):

    actions = {}

    for agent in agents:

        observation = env.get_observation(agent)
        action_space = env.get_action_space(agent)

        action_object, executed_name = decoder.decode(
            "SLEEP",
            observation,
            action_space
        )

        actions[agent] = action_object

    observations, rewards, dones, infos = env.parallel_step(
        actions
    )

    print(f"\nStep: {step + 1}")

    print("Blue termination flags:")

    for agent in agents:
        print(agent, ":", dones.get(agent))

    print("Blue rewards:")

    for agent in agents:
        print(agent, ":", rewards.get(agent))

    if all(dones.get(agent, False) for agent in agents):
        print("\nAll Blue agents terminated.")
        break

print("\nTEST COMPLETED")
