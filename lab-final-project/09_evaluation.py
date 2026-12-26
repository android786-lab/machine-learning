"""Step 9. Compare models with internal and held-out label scores.

Run in VS Code: open this file and click Run Python File.
Run 08_patterns.py first, or just run main.py.
"""

from runtime import load_state, save_state
from steps import step_09_evaluation

if __name__ == "__main__":
    state = step_09_evaluation(load_state())
    save_state(state)
    print("Step 9 finished. Next file: 10_conclusion.py")
