
from environment.cyborg_setup import create_cyborg_environment

cyborg = create_cyborg_environment(steps=5, seed=42)
cyborg.reset(seed=42)

observation = cyborg.get_observation("blue_agent_0")

data = (
    observation.data
    if hasattr(observation, "data")
    else observation
)

print("\n========== CAGE4 OBSERVATION FIELD INSPECTION ==========")

for hostname, host_data in data.items():

    if not isinstance(host_data, dict):
        continue

    if "System info" not in host_data:
        continue

    print(f"\nHOST: {hostname}")

    for field in [
        "System info",
        "Interface",
        "Sessions",
        "Processes",
        "User Info"
    ]:

        value = host_data.get(field)

        print(f"\n{field}:")

        if isinstance(value, list):
            print("Count:", len(value))

            for item in value[:3]:
                print(repr(item))

        else:
            print(repr(value))

    break

print("\n========== INSPECTION COMPLETED ==========")
