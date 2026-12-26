"""Step 6. Fit the Gaussian mixture and score unusual rows.

Run in VS Code: open this file and click Run Python File.
Run 05_agglomerative.py first, or just run main.py.
"""

from runtime import load_state, save_state
from steps import step_06_gmm

if __name__ == "__main__":
    state = step_06_gmm(load_state())
    save_state(state)
    print("Step 6 finished. Next file: 07_som.py")
