"""Step 4. Fit K-Means and choose k by silhouette.

Run in VS Code: open this file and click Run Python File.
Run 03_pca.py first, or just run main.py.
"""

from runtime import load_state, save_state
from steps import step_04_kmeans

if __name__ == "__main__":
    state = step_04_kmeans(load_state())
    save_state(state)
    print("Step 4 finished. Next file: 05_agglomerative.py")
