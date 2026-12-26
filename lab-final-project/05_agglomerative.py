"""Step 5. Fit agglomerative clustering and compare linkages.

Run in VS Code: open this file and click Run Python File.
Run 04_kmeans.py first, or just run main.py.
"""

from runtime import load_state, save_state
from steps import step_05_agglomerative

if __name__ == "__main__":
    state = step_05_agglomerative(load_state())
    save_state(state)
    print("Step 5 finished. Next file: 06_gmm.py")
