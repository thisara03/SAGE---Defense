print("===== SAGE-Defence Monitoring System =====")

network_traffic = [
    120,
    150,
    180,
    900,
    140,
    110
]

for traffic in network_traffic:

    print("Network traffic:", traffic)

    if traffic > 500:
        print("WARNING: Suspicious network activity detected!")

    else:
        print("Status: Normal")

print("===== Monitoring Completed =====")