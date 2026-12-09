from CybORG.Simulator.Scenarios.EnterpriseScenarioGenerator import SUBNET


# CAGE4 enterprise subnet names
ENTERPRISE_SUBNETS = {
    subnet.name: subnet.value
    for subnet in SUBNET
}


# CIDR-to-name mapping from CAGE4 scenario definition
SUBNET_CIDR_TO_NAME = {
    "10.0.22.0/24": SUBNET.RESTRICTED_ZONE_A.value,
    "10.0.198.0/24": SUBNET.OPERATIONAL_ZONE_A.value,
    "10.0.167.0/24": SUBNET.RESTRICTED_ZONE_B.value,
    "10.0.112.0/24": SUBNET.OPERATIONAL_ZONE_B.value,
    "10.0.110.0/24": SUBNET.CONTRACTOR_NETWORK.value,
    "10.0.220.0/24": SUBNET.PUBLIC_ACCESS_ZONE.value,
    "10.0.21.0/24": SUBNET.ADMIN_NETWORK.value,
    "10.0.178.0/24": SUBNET.OFFICE_NETWORK.value,
    "10.0.51.0/24": SUBNET.INTERNET.value,
}


def get_subnet_names():
    return list(ENTERPRISE_SUBNETS.values())


def get_subnet_name(enum_name):
    return ENTERPRISE_SUBNETS.get(enum_name)


def get_subnet_name_from_cidr(cidr):
    return SUBNET_CIDR_TO_NAME.get(str(cidr))