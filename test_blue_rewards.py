
from environment.cyborg_setup import create_cyborg_environment

BLUE_AGENTS = [
    "blue_agent_0",
    "blue_agent_1",
    "blue_agent_2",
    "blue_agent_3",
    "blue_agent_4"
]

env = create_cyborg_environment(steps=10, seed=42)
env.reset()

print("\nSAGE-DEFENCE: CAGE4 REWARD DISTRIBUTION TEST")

for step in range(5):

    actions = {}

    for agent in BLUE_AGENTS:
        actions[agent] = env.get_action_space(agent)

    # Use the actual CAGE4 Sleep action through our decoder.
    from environment.action_decoder import ActionDecoder

    decoder = ActionDecoder()

    for agent in BLUE_AGENTS:
        observation = env.get_observation(agent)
        action_space = env.get_action_space(agent)

        action, executed_name = decoder.decode(
            "SLEEP",
            observation,
            action_space
        )

        actions[agent] = action

    observations, rewards, dones, infos = env.parallel_step(actions)

    print(f"\nStep: {step + 1}")

    for agent in BLUE_AGENTS:
        agent_reward = rewards.get(agent, {})
        print(f"{agent}: {agent_reward}")

    if all(dones.get(agent, False) for agent in BLUE_AGENTS):
        print("\nEpisode terminated.")
        break
