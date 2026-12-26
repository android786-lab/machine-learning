"""Step 7. Train the MiniSom map and score quantization error.

Run in VS Code: open this file and click Run Python File.
Run 06_gmm.py first, or just run main.py.
"""

from runtime import load_state, save_state
from steps import step_07_som

if __name__ == "__main__":
    state = step_07_som(load_state())
    save_state(state)
    print("Step 7 finished. Next file: 08_patterns.py")
