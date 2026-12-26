"""Step 3. Reduce the scaled features with PCA.

Run in VS Code: open this file and click Run Python File.
Run 02_preprocess.py first, or just run main.py.
"""

from runtime import load_state, save_state
from steps import step_03_pca

if __name__ == "__main__":
    state = step_03_pca(load_state())
    save_state(state)
    print("Step 3 finished. Next file: 04_kmeans.py")
