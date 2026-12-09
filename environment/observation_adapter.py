
import ipaddress
import numpy as np


class ObservationAdapter:

    FEATURE_NAMES = [
        # Infrastructure features
        "total_hosts",
        "hosts_with_sessions",
        "hosts_with_processes",
        "total_interfaces",
        "total_sessions",
        "total_processes",
        "total_users",
        "linux_hosts",
        "windows_hosts",
        "unique_subnets",

        # Security-observation features
        "process_records_with_connections",
        "connection_event_count",
        "unique_remote_ips",
        "unique_remote_ports",
        "off_subnet_connection_count",
        "process_records_with_pid",
    ]

    @property
    def feature_names(self):
        return self.FEATURE_NAMES.copy()

    @staticmethod
    def _as_list(value):
        return value if isinstance(value, list) else []

    @staticmethod
    def _parse_ip(value):
        try:
            return ipaddress.ip_address(str(value))
        except (ValueError, TypeError):
            return None

    @staticmethod
    def _parse_network(value):
        try:
            return ipaddress.ip_network(str(value), strict=False)
        except (ValueError, TypeError):
            return None

    def extract_features(self, observation):

        data = (
            observation.data
            if hasattr(observation, "data")
            else observation
        )

        if not isinstance(data, dict):
            raise TypeError("Observation must be a dictionary")

        host_count = 0
        hosts_with_sessions = 0
        hosts_with_processes = 0

        total_interfaces = 0
        total_sessions = 0
        total_processes = 0
        total_users = 0

        linux_hosts = 0
        windows_hosts = 0

        unique_subnets = set()

        process_records_with_connections = 0
        connection_event_count = 0
        process_records_with_pid = 0

        unique_remote_ips = set()
        unique_remote_ports = set()
        off_subnet_connection_count = 0

        for hostname, host_data in data.items():

            if not isinstance(host_data, dict):
                continue

            if "System info" not in host_data:
                continue

            host_count += 1

            interfaces = self._as_list(
                host_data.get("Interface", [])
            )

            sessions = self._as_list(
                host_data.get("Sessions", [])
            )

            processes = self._as_list(
                host_data.get("Processes", [])
            )

            users = self._as_list(
                host_data.get("User Info", [])
            )

            total_interfaces += len(interfaces)
            total_sessions += len(sessions)
            total_processes += len(processes)
            total_users += len(users)

            if sessions:
                hosts_with_sessions += 1

            if processes:
                hosts_with_processes += 1

            host_subnets = []

            for interface in interfaces:

                if not isinstance(interface, dict):
                    continue

                subnet = interface.get("Subnet")

                if subnet is not None:
                    network = self._parse_network(subnet)

                    if network is not None:
                        host_subnets.append(network)
                        unique_subnets.add(str(network))

            system_info = host_data.get("System info", {})

            if isinstance(system_info, dict):

                os_type = str(
                    system_info.get("OSType", "")
                ).lower()

                if "linux" in os_type:
                    linux_hosts += 1

                elif "windows" in os_type:
                    windows_hosts += 1

            for process in processes:

                if not isinstance(process, dict):
                    continue

                if (
                    process.get("PID") is not None
                    or process.get("pid") is not None
                ):
                    process_records_with_pid += 1

                connections = self._as_list(
                    process.get("Connections", [])
                )

                valid_connections = [
                    connection
                    for connection in connections
                    if isinstance(connection, dict)
                ]

                if valid_connections:
                    process_records_with_connections += 1

                for connection in valid_connections:

                    connection_event_count += 1

                    remote_ip = self._parse_ip(
                        connection.get("remote_address")
                    )

                    if remote_ip is not None:

                        unique_remote_ips.add(str(remote_ip))

                        if host_subnets and not any(
                            remote_ip in network
                            for network in host_subnets
                        ):
                            off_subnet_connection_count += 1

                    remote_port = connection.get("remote_port")

                    if remote_port is not None:
                        try:
                            port = int(remote_port)

                            if 0 <= port <= 65535:
                                unique_remote_ports.add(port)

                        except (ValueError, TypeError):
                            pass

        features = [
            host_count,
            hosts_with_sessions,
            hosts_with_processes,
            total_interfaces,
            total_sessions,
            total_processes,
            total_users,
            linux_hosts,
            windows_hosts,
            len(unique_subnets),

            process_records_with_connections,
            connection_event_count,
            len(unique_remote_ips),
            len(unique_remote_ports),
            off_subnet_connection_count,
            process_records_with_pid,
        ]

        return np.log1p(
            np.asarray(features, dtype=np.float32)
        )

    def encode(self, observation):
        return self.extract_features(observation)
