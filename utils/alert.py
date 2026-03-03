from datetime import datetime

def send_alert(message):
    timestamp = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    alert_message = f"[{timestamp}] ALERT: {message}\n"

    print(alert_message)

    with open("../alerts.log", "a") as f:
        f.write(alert_message)
