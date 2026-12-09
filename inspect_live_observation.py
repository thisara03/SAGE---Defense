from pprint import pprint
from environment.cyborg_setup import create_cyborg_environment

cyborg = create_cyborg_environment()
cyborg.reset(seed=42)

print("\n=== INITIAL BLUE OBSERVATION ===")
obs = cyborg.get_observation("blue_agent_0")
pprint(obs.data if hasattr(obs, "data") else obs)

print("\n=== BLUE AGENT LAST ACTION ===")
try:
    pprint(cyborg.get_last_action("blue_agent_0"))
except Exception as error:
    print(type(error).__name__, error)
