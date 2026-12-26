import os

os.environ["LAB_SHOW_PLOTS"] = "0"

from dashboard import open_dashboard
from runtime import reset_figures, save_state
from steps import STEPS

def main():
    print("Group 16 - Unusual traffic")
    print("Running the project. Please wait.")
    print()
    reset_figures()
    state = {}
    for step in STEPS:
        state = step(state)
        save_state(state)
        print()
    print("All steps finished.")
    print("Opening the result screen in the browser.")
    server, url = open_dashboard(open_browser=True)
    print("If the browser does not open, copy this address:")
    print(url)
    print("After viewing the screen, press Enter here.")
    try:
        input()
    except EOFError:
        pass
    server.shutdown()

if __name__ == "__main__":
    main()
