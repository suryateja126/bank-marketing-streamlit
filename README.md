# Bank Marketing Performance Analysis — Standalone Streamlit Dashboard

A standalone, interactive Business Intelligence (BI) dashboard built with **Python**, **Streamlit**, **Pandas**, **NumPy**, and **Plotly** to analyse direct telemarketing term-deposit campaigns from a Portuguese retail banking institution (**UCI Bank Marketing Dataset**; Moro, Cortez & Rita, 2014).

This application reproduces and operationalises the complete preprocessing pipeline, discretisation logic, exploratory segmentation, and sensitivity analysis from the **DAS7000 Data Analytics and Visualisation** portfolio study—running 100% locally on a Windows PC without Google Colab, cloud hosting, API keys, or tunnelling services.

---

## 1. Project Folder Structure

```text
Bank_Marketing_Streamlit/
├── app.py                     # Standalone Streamlit BI dashboard application
├── requirements.txt           # Python package dependencies
├── bank-full-proper-csv.csv   # Raw 45,211-record UCI Bank Marketing dataset
└── README.md                  # Windows setup, execution, and validation guide
```

---

## 2. Prerequisites

- **Operating System:** Windows 10 or Windows 11 (64-bit)
- **Python:** Python 3.10 or newer (verified up to Python 3.14)
- **Web Browser:** Microsoft Edge, Google Chrome, or Mozilla Firefox

Verify your Python installation in **PowerShell** or **Command Prompt (`cmd`)**:

```powershell
python --version
```

---

## 3. Local Windows Installation Instructions

Open **Windows PowerShell** (or **Command Prompt**) and navigate to the `Bank_Marketing_Streamlit` directory:

### Option A — Windows PowerShell (Recommended)

```powershell
# 1. Navigate to the project folder
cd "Bank_Marketing_Streamlit"

# 2. Create an isolated virtual environment
python -m venv .venv

# 3. Activate the virtual environment
.\.venv\Scripts\Activate.ps1

# (If PowerShell script execution is restricted, run this once for the current session:)
# Set-ExecutionPolicy -Scope Process -ExecutionPolicy Bypass

# 4. Upgrade pip and install required packages
python -m pip install --upgrade pip
pip install -r requirements.txt
```

### Option B — Windows Command Prompt (`cmd.exe`)

```bat
cd Bank_Marketing_Streamlit
python -m venv .venv
.venv\Scripts\activate.bat
pip install -r requirements.txt
```

---

## 4. Running the Dashboard Locally

With `bank-full-proper-csv.csv` located in the same `Bank_Marketing_Streamlit` folder as `app.py`, execute:

```powershell
streamlit run app.py
```

- Streamlit starts a local web server and automatically opens your default browser at:
  `http://localhost:8501`
- To stop the server at any time, press **`Ctrl + C`** in the terminal window.

---

## 5. Analytical Methodology & Features

### Reused Notebook Preprocessing Pipeline
1. **Target Encoding:** Maps string target `y` (`'yes'` / `'no'`) to numeric `subscribed` (`1` / `0`).
2. **Missingness Preservation:** Retains `'unknown'` categories (`poutcome`, `contact`, `education`, `job`) and `pdays = -1` (`previous = 0`) explicitly rather than dropping or imputing rows, preserving all **45,211** validated records.
3. **Feature Discretisation (`pd.cut`):**
   - `age_group`: `18-29`, `30-39`, `40-49`, `50-59`, `60+`
   - `balance_group`: `Negative` (`< €0`), `Zero` (`€0`), `Low` (`€1–€1,000`), `Medium` (`€1,001–€5,000`), `High` (`> €5,000`)
   - `campaign_group`: `1`, `2-3`, `4-6`, `7+` contacts
4. **Calendar Ordering:** Orders `month` chronologically (`jan` through `dec`).
5. **Pre-Call Target Leakage Guardrail:** Excludes ex-post call `duration` from segmentation filters and targeting recommendations.

### Interactive Sidebar Controls
- **8 Dynamic Multi-Select Filters:** Age Group, Occupation, Marital Status, Education, Month, Contact Method, Campaign Frequency, and Previous Campaign Outcome.
- **Reset All Filters Button:** One-click restoration to the full 45,211-record baseline.
- **Navigation Mode Switch:** Toggle between **Tabbed Sections** (optimised for live executive presentations) and **Single-Page Full Report**.

### Five Structured Dashboard Sections
1. **Executive Overview:** Term-deposit subscription distribution, account balance tier conversion performance, operational indicators, and a dynamic rate-vs-volume leader matrix.
2. **Customer Segmentation:** Lifecycle age U-curve, ranked horizontal occupation conversion rates, education conversion rates, marital status conversion rates, and drill-down summary tables.
3. **Campaign Performance:** Dual-axis monthly conversion rate (`%`) vs. outreach volume (`n`) trend chart (eliminating denominator blindness), contact channel effectiveness, contact frequency decay, and prior campaign outcome carry-over.
4. **Sensitivity Analysis:** Clearly separates **Part A (Invariant Full-Dataset Benchmark, N = 45,211)**—evaluating `contact != 'unknown'` exclusion (`14.78%`, `+3.09 pp`) and Tukey `1.5 × IQR` balance outlier diagnostics (`16.22%` outliers vs. `11.17%` inliers)—from **Part B (Active Filtered Subset Comparison)**.
5. **Business Insights & Recommendations:** Dynamic evidence-backed customer targeting, channel/seasonal pacing, 3-contact cap pilot proposals, and strict observational/methodological limitations avoiding unsupported causal claims.

---

## 6. Baseline Validation Reference (Unfiltered State)

When launched with all filters at default (or after clicking **Reset All Filters**), verify the four dynamically calculated KPI cards against the portfolio baseline:

| KPI Metric | Verified Unfiltered Baseline |
| :--- | :--- |
| **Total Customer Records** | `45,211` |
| **Total Subscriptions** | `5,289` |
| **Conversion Rate (%)** | `11.70%` (`11.6985%`) |
| **Average Account Balance (€)** | `€1,362.27` (`Median: €448.00`) |

---

## 7. Troubleshooting

- **`Dataset file not found` alert:** Ensure you run `streamlit run app.py` from inside `Bank_Marketing_Streamlit/` with `bank-full-proper-csv.csv` present in the same directory. An interactive CSV uploader fallback is also built into the UI if the file is moved.
- **Port `8501` already in use:** Run `streamlit run app.py --server.port 8502`.
- **Empty filter warning (`0` records):** Click **🔄 Reset All Filters** at the top of the left sidebar to restore all eight filter dimensions.
