"""Step 1. Load and explore the traffic table.

Run in VS Code: open this file and click Run Python File.
To run the whole project at once, open main.py and click Run Python File.
"""

from runtime import load_state, save_state
from steps import step_01_load_data

if __name__ == "__main__":
    state = step_01_load_data({})
    save_state(state)
    print("Step 1 finished. Next file: 02_preprocess.py")
