import unittest

from environment.observation_adapter import ObservationAdapter
from environment.observation_memory import ObservationMemory


class ObservationMemoryTests(unittest.TestCase):

    def setUp(self):
        self.adapter = ObservationAdapter()

        self.memory = ObservationMemory(
            agent_names=("blue_agent_0", "blue_agent_1"),
            adapter=self.adapter,
        )

    @staticmethod
    def host_record():
        return {
            "System info": {"OSType": "Linux"},
            "Interface": [{"Subnet": "10.0.0.0/24"}],
            "Sessions": [{"ID": 1}],
            "Processes": [
                {
                    "PID": 123,
                    "Connections": [
                        {
                            "remote_address": "8.8.8.8",
                            "remote_port": 443,
                        }
                    ],
                }
            ],
            "User Info": [{"username": "operator"}],
        }

    def test_sparse_action_result_retains_known_host_features(self):
        initial = self.memory.update(
            "blue_agent_0",
            {"success": "UNKNOWN", "host_a": self.host_record()},
        )

        updated = self.memory.update(
            "blue_agent_0",
            {"success": "TRUE", "action": "Monitor"},
        )

        self.assertEqual(initial.shape, (16,))
        self.assertTrue((initial > 0).any())
        self.assertTrue((updated > 0).any())
        self.assertEqual(initial.tolist(), updated.tolist())

        status = self.memory.status("blue_agent_0")

        self.assertEqual(status["known_host_count"], 1)
        self.assertEqual(status["latest_success"], "TRUE")
        self.assertEqual(status["latest_action"], "Monitor")
        self.assertEqual(status["max_host_age_steps"], 1)
        self.assertEqual(
            status["host_field_age_steps"]["host_a"],
            {field: 1 for field in self.memory.host_record_keys},
        )

    def test_host_age_increases_when_host_is_not_reobserved(self):
        self.memory.update(
            "blue_agent_0",
            {"host_a": self.host_record()},
        )

        first_status = self.memory.status("blue_agent_0")
        self.assertEqual(first_status["host_age_steps"]["host_a"], 0)

        self.memory.update(
            "blue_agent_0",
            {"success": "IN_PROGRESS"},
        )
        self.memory.update(
            "blue_agent_0",
            {"success": "IN_PROGRESS", "action": "Sleep"},
        )

        status = self.memory.status("blue_agent_0")

        self.assertEqual(status["observation_step"], 3)
        self.assertEqual(status["host_age_steps"]["host_a"], 2)
        self.assertEqual(status["max_host_age_steps"], 2)

    def test_host_age_resets_when_host_reappears(self):
        self.memory.update(
            "blue_agent_0",
            {"host_a": self.host_record()},
        )
        self.memory.update(
            "blue_agent_0",
            {"success": "IN_PROGRESS"},
        )

        aged_status = self.memory.status("blue_agent_0")
        self.assertEqual(aged_status["host_age_steps"]["host_a"], 1)

        self.memory.update(
            "blue_agent_0",
            {"host_a": {"Processes": [{"PID": 456}]}},
        )

        refreshed_status = self.memory.status("blue_agent_0")
        snapshot = self.memory.snapshot("blue_agent_0")

        self.assertEqual(refreshed_status["host_age_steps"]["host_a"], 0)
        self.assertEqual(snapshot["host_a"]["Processes"], [{"PID": 456}])
        self.assertIn("System info", snapshot["host_a"])
        self.assertIn("Interface", snapshot["host_a"])

    def test_partial_host_update_preserves_unmentioned_fields(self):
        self.memory.update(
            "blue_agent_0",
            {"host_a": self.host_record()},
        )

        self.memory.update(
            "blue_agent_0",
            {"host_a": {"Sessions": []}},
        )

        snapshot = self.memory.snapshot("blue_agent_0")

        self.assertIn("System info", snapshot["host_a"])
        self.assertIn("Processes", snapshot["host_a"])
        self.assertEqual(snapshot["host_a"]["Sessions"], [])

        features = self.adapter.extract_features(snapshot)

        self.assertEqual(features.shape, (16,))
        self.assertEqual(float(features[4]), 0.0)

        field_ages = self.memory.status(
            "blue_agent_0"
        )["host_field_age_steps"]["host_a"]

        self.assertEqual(field_ages["Sessions"], 0)
        for field_name in (
            set(self.memory.host_record_keys) - {"Sessions"}
        ):
            self.assertEqual(field_ages[field_name], 1)

    def test_field_ages_are_independent_for_partial_host_updates(self):
        self.memory.update(
            "blue_agent_0",
            {"host_a": self.host_record()},
        )
        self.memory.update(
            "blue_agent_0",
            {"success": "IN_PROGRESS"},
        )
        self.memory.update(
            "blue_agent_0",
            {"host_a": {"Processes": [{"PID": 456}]}},
        )

        status = self.memory.status("blue_agent_0")
        field_ages = status["host_field_age_steps"]["host_a"]

        self.assertEqual(status["host_age_steps"]["host_a"], 0)
        self.assertEqual(field_ages["Processes"], 0)

        for field_name in (
            set(self.memory.host_record_keys) - {"Processes"}
        ):
            self.assertEqual(field_ages[field_name], 2)

        self.assertEqual(status["host_unobserved_fields"]["host_a"], [])

    def test_never_observed_evidence_fields_are_marked_unknown(self):
        self.memory.update(
            "blue_agent_0",
            {"host_a": {"Processes": [{"PID": 456}]}},
        )

        status = self.memory.status("blue_agent_0")

        self.assertEqual(
            status["host_field_age_steps"]["host_a"],
            {"Processes": 0},
        )
        self.assertEqual(
            set(status["host_unobserved_fields"]["host_a"]),
            set(self.memory.host_record_keys) - {"Processes"},
        )

    def test_memory_is_isolated_between_agents(self):
        self.memory.update(
            "blue_agent_0",
            {"host_a": self.host_record()},
        )

        agent_1_features = self.memory.update(
            "blue_agent_1",
            {"success": "IN_PROGRESS"},
        )

        self.assertEqual(len(self.memory.snapshot("blue_agent_0")), 1)
        self.assertEqual(len(self.memory.snapshot("blue_agent_1")), 0)
        self.assertEqual(
            self.memory.status("blue_agent_1")["host_field_age_steps"],
            {},
        )
        self.assertFalse((agent_1_features > 0).any())

    def test_reset_clears_only_selected_agent(self):
        self.memory.update(
            "blue_agent_0",
            {"host_a": self.host_record()},
        )

        self.memory.update(
            "blue_agent_1",
            {"host_b": self.host_record()},
        )

        self.memory.reset("blue_agent_0")

        self.assertEqual(self.memory.snapshot("blue_agent_0"), {})
        self.assertEqual(
            self.memory.status("blue_agent_0")["host_field_age_steps"],
            {},
        )
        self.assertEqual(len(self.memory.snapshot("blue_agent_1")), 1)
        self.assertEqual(
            set(self.memory.status("blue_agent_1")["host_field_age_steps"]["host_b"]),
            set(self.memory.host_record_keys),
        )

        zero_features = self.memory.update(
            "blue_agent_0",
            {"success": "IN_PROGRESS"},
        )

        self.assertFalse((zero_features > 0).any())

    def test_unknown_agent_is_rejected(self):
        with self.assertRaises(KeyError):
            self.memory.update(
                "blue_agent_9",
                {"success": "TRUE"},
            )

    def test_invalid_observation_is_rejected(self):
        with self.assertRaises(TypeError):
            self.memory.update("blue_agent_0", None)


if __name__ == "__main__":
    unittest.main(verbosity=2)
