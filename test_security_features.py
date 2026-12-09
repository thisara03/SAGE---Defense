

import ipaddress
import numpy as np

from environment.observation_adapter import ObservationAdapter


def main():
    adapter = ObservationAdapter()

    # Synthetic observation following the CAGE4 host structure
    observation = {
        "success": True,

        "host_a": {
            "System info": {
                "Hostname": "host_a",
                "OSType": "Linux"
            },

            "Interface": [
                {
                    "Subnet": ipaddress.ip_network("10.0.22.0/24"),
                    "ip_address": ipaddress.ip_address("10.0.22.10")
                }
            ],

            "Processes": [
                {
                    "PID": 1001,
                    "Connections": [
                        {
                            "local_address": ipaddress.ip_address("10.0.22.10"),
                            "local_port": 50000,
                            "remote_address": ipaddress.ip_address("8.8.8.8"),
                            "remote_port": 443
                        },
                        {
                            "local_address": ipaddress.ip_address("10.0.22.10"),
                            "local_port": 50001,
                            "remote_address": ipaddress.ip_address("10.0.22.20"),
                            "remote_port": 80
                        }
                    ]
                },

                {
                    "PID": 1002
                }
            ]
        }
    }

    # Extract features
    features = adapter.extract_features(observation)

    print("\n========== SECURITY FEATURE TEST ==========")

    print("\nExtracted Features:")

    for name, value in zip(adapter.feature_names, features):
        print(f"{name:40s}: {value:.4f}")

    print("\nFeature vector shape:", features.shape)
    print("Feature vector dtype:", features.dtype)

    # Basic validation
    assert features.shape == (16,), "Incorrect feature vector size"
    assert features.dtype == np.float32, "Incorrect feature data type"

    # Verify security-related features
    expected_values = {
        "process_records_with_connections": 1,
        "connection_event_count": 2,
        "unique_remote_ips": 2,
        "unique_remote_ports": 2,
        "off_subnet_connection_count": 1,
        "process_records_with_pid": 2
    }

    feature_indices = {
        name: index
        for index, name in enumerate(adapter.feature_names)
    }

    for feature_name, expected_count in expected_values.items():

        index = feature_indices[feature_name]
        actual_value = features[index]
        expected_value = np.log1p(expected_count)

        assert np.isclose(
            actual_value,
            expected_value
        ), (
            f"{feature_name} failed: "
            f"expected {expected_value}, got {actual_value}"
        )

        print(f"[PASS] {feature_name}")

    print("\nALL SECURITY FEATURE TESTS PASSED")


if __name__ == "__main__":
    main()
