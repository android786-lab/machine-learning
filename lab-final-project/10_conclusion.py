"""Step 10. Print the final comparison and sanity checks.

Run in VS Code: open this file and click Run Python File.
Run 09_evaluation.py first, or just run main.py.
"""

from runtime import load_state, save_state
from steps import step_10_conclusion

if __name__ == "__main__":
    state = step_10_conclusion(load_state())
    save_state(state)
    print("Step 10 finished. The project run is complete.")
