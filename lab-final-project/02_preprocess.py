"""Step 2. Drop the label and scale the features.

Run in VS Code: open this file and click Run Python File.
Run 01_load_data.py first, or just run main.py.
"""

from runtime import load_state, save_state
from steps import step_02_preprocess

if __name__ == "__main__":
    state = step_02_preprocess(load_state())
    save_state(state)
    print("Step 2 finished. Next file: 03_pca.py")
