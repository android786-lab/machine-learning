"""Step 8. Describe clusters and flag unusual traffic patterns.

Run in VS Code: open this file and click Run Python File.
Run 07_som.py first, or just run main.py.
"""

from runtime import load_state, save_state
from steps import step_08_patterns

if __name__ == "__main__":
    state = step_08_patterns(load_state())
    save_state(state)
    print("Step 8 finished. Next file: 09_evaluation.py")
