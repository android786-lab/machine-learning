"""Open the result screen for the last completed run.

Run in VS Code: open this file and click Run Python File.
Pehle main.py chal chuka hona chahiye.
"""

from dashboard import open_dashboard

if __name__ == "__main__":
    server, url = open_dashboard(open_browser=True)
    print("The result screen should open in the browser.")
    print("Press Enter in this terminal to close it.")
    try:
        input()
    except EOFError:
        pass
    server.shutdown()
