# Numerical Programming — Project 1
**Title:** Detecting Drowsy and Erratic Driving from Sparse Steering-Wheel Sensor Data: Trajectory Reconstruction by Spline Interpolation, Steering Rate by Numerical Differentiation, and K-Means Clustering  
**Author:** Luka Beradze (Kutaisi International University)

---

## 1. Project Structure
```text
p1_np_beradze_luka/
├── README_beradze_luka.md
├── code/
│   └── p1_np_beradze_luka_main.py
├── data/
│   └── p1_np_beradze_luka_steering_data.csv
├── results/
│   ├── p1_np_beradze_luka_fig1_reconstruction.png
│   ├── p1_np_beradze_luka_fig2_differentiation.png
│   ├── p1_np_beradze_luka_fig3_clustering.png
│   ├── p1_np_beradze_luka_fig4_sensitivity.png
│   └── p1_np_beradze_luka_results_log.txt
├── report/
│   ├── p1_np_beradze_luka_report.tex
│   └── p1_np_beradze_luka_report.pdf
└── presentation/
    ├── p1_np_beradze_luka_presentation.tex
    └── p1_np_beradze_luka_presentation.pdf
```

---

## 2. Environment & Requirements
- **Python:** 3.9+
- **Required Python packages:**
  - `numpy`
  - `scipy`
  - `matplotlib`
- **LaTeX:** Standard distribution (TeX Live / MiKTeX / Overleaf) with `pdflatex` and `beamer`.

Install Python dependencies if needed:
```bash
pip install numpy scipy matplotlib
```

---

## 3. How to Run (Reproducibility)
From the root directory of the project, execute:
```bash
python code/p1_np_beradze_luka_main.py
```

- **Determinism:** All random sampling (packet dropout, Gaussian sensor noise, and K-Means initializations) uses fixed seed `SEED = 42`. Re-running the script reproduces identical numerical results and figures.
- **Total Run Time:** **~2.2 seconds** on a standard laptop (verified: `2.19 seconds`), well within the `< 10 min` requirement.

---

## 4. Expected Outputs
Running `p1_np_beradze_luka_main.py` automatically generates:
1. `data/p1_np_beradze_luka_steering_data.csv` — Baseline sparse noisy steering dataset (841 observed points, 30% dropout, $\sigma = 0.15^\circ$) alongside exact analytical ground truth.
2. `results/p1_np_beradze_luka_results_log.txt` — Full numerical log matching all tables and values in the report:
   - Custom Thomas Natural Cubic Spline vs. SciPy verification (`3.553e-15 deg`)
   - Baseline interpolation comparison (Linear, PCHIP, Natural Spline, Not-a-Knot Spline)
   - Finite-difference rate comparison ($O(h)$, $O(h^2)$, $O(h^4)$)
   - K-Means clustering results (`95.83%` accuracy, 23/24 windows)
   - Sensitivity Studies 1–3 (dropout sparsity, step-size $h$ & `float64`/`float32` precision, and noise perturbation)
3. Four 200-DPI plots in `results/`:
   - `p1_np_beradze_luka_fig1_reconstruction.png`
   - `p1_np_beradze_luka_fig2_differentiation.png`
   - `p1_np_beradze_luka_fig3_clustering.png`
   - `p1_np_beradze_luka_fig4_sensitivity.png`

---

## 5. Compiling the Report and Presentation PDFs
From the respective directories (or in Overleaf):
```bash
cd report
pdflatex p1_np_beradze_luka_report.tex
pdflatex p1_np_beradze_luka_report.tex

cd ../presentation
pdflatex p1_np_beradze_luka_presentation.tex
pdflatex p1_np_beradze_luka_presentation.tex
```
