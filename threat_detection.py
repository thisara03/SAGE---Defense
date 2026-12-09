
print("===== SAGE-Defence Threat Detection =====")

events = [
    {"ip": "192.168.1.10", "failed_logins": 2},
    {"ip": "192.168.1.20", "failed_logins": 12},
    {"ip": "192.168.1.30", "failed_logins": 5},
    {"ip": "192.168.1.40", "failed_logins": 20}
]

with open("security_log.txt", "w") as log_file:

    for event in events:
        ip = event["ip"]
        attempts = event["failed_logins"]

        if attempts >= 10:
            message = f"ALERT: Possible brute-force attack from {ip}"
            print(message)
            log_file.write(message + "\n")

        else:
            print(f"Normal activity from {ip}")

print("\nMonitoring completed.")
print("Security alerts saved to security_log.txt")
