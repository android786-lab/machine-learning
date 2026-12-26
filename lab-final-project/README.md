# Group 16 – Network Traffic Anomaly Detection

Unsupervised lab that looks for unusual network traffic. The program scales the traffic features, reduces them with PCA, and compares four methods:

- K-Means
- Agglomerative clustering
- Gaussian Mixture Models
- Self-Organizing Map (MiniSom)

Labels are loaded only so the results can be scored at the end. They are dropped before any model is fit.

Project samajhne ke liye `GUIDED_SAMAJH.md` parho. Us mein har file, models, VS Code run, aur viva ke live changes likhe hain.

## Run it in VS Code

1. `File → Open Folder` and choose this `lab-final-project` folder.
2. Open `main.py`.
3. Check the bottom-right corner. The interpreter should be `.venv`.
4. Click **Run Python File**, the play button at the top right.

The terminal prints the tables. The charts are saved in `figures`.
When the run finishes, the result screen opens in the browser.
After you finish looking, press Enter in the terminal.

If you only want to reopen that screen, run `show_results.py`.

You can also run the numbered files in order:

- `01_load_data.py`
- `02_preprocess.py`
- `03_pca.py`
- `04_kmeans.py`
- `05_agglomerative.py`
- `06_gmm.py`
- `07_som.py`
- `08_patterns.py`
- `09_evaluation.py`
- `10_conclusion.py`

If `data/KDDTrain+.txt` is missing, the program builds a synthetic traffic sample and still finishes.

## Setup on a new computer

```powershell
python -m venv .venv
Set-ExecutionPolicy -Scope Process -ExecutionPolicy Bypass
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
pip install -r requirements.txt
```

Then open `main.py` and click **Run Python File**.

## Dataset

Put the NSL-KDD file here if you have it:

```text
data/KDDTrain+.txt
data/KDDTest+.txt
```

The loader expects 41 features plus label and difficulty. A header row is not required.

Live demo ke liye 3 chhoti files `demo_files` folder mein hain. Ek file copy karke `data` folder mein rakho, phir `main.py` chalao. Steps `demo_files/KAISE_TEST_KAREN.md` mein hain.

## Project layout

```text
lab-final-project/
├── main.py
├── show_results.py
├── 01_load_data.py ... 10_conclusion.py
├── config.py
├── helpers.py
├── runtime.py
├── steps.py
├── dashboard.py
├── requirements.txt
├── README.md
├── GUIDED_SAMAJH.md
├── demo_files/
└── data/
```
