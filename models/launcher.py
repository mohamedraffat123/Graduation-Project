import subprocess
import time

PYTHON = "/home/team_extreme/venvs/jupyter/bin/python"

while True:

    try:
        print("\n====================")
        print("Starting Smart_Glasses...")
        print("====================\n")

        Smart_Glasses = subprocess.Popen(
            [PYTHON, "/home/team_extreme/models/smart_glasses.py"]
        )

        Smart_Glasses.wait()
        
        time.sleep(2)

        print("\n====================")
        print("Starting NLP...")
        print("====================\n")

        subprocess.run(
            [PYTHON, "/home/team_extreme/models/NLP.py"]
        )

        print("\n====================")
        print("Returning To Smart_Glasses...")
        print("====================\n")

        time.sleep(1)

    except KeyboardInterrupt:
        print("Launcher Stopped")
        break

    except Exception as e:
        print(f"Launcher Error: {e}")
        time.sleep(2)
