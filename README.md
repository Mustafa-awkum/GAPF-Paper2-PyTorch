# GAPF Model — Global Warming Impact on Marine Ecosystems — PyTorch

> **Reproduction of:** Alhakami, Kamal, Sulaiman et al. (2022), Symmetry 14(10):2023
> **Original Paper:** https://doi.org/10.3390/sym14102023

## Business / Research Impact
- **Climate / Environment / Fisheries:** How greenhouse gases → temperature → plankton → fish population.
- **Policy:** Helps understand long-term impact of warming on marine food chain.
- **Method:** Same ANN + optimization workflow used in forecasting, climate modelling, and R&D.

## What This Project Does
- System: 4 coupled ODEs — W (Greenhouse Gases), X (Temperature), Y (Plankton), Z (Fish)
- Data Generation: RK4, t = 0 to 50, step 0.04, 1251 points
- Model: MLP in PyTorch (MATLAB nftool-style)
- Split: 70% Train / 15% Validation / 15% Test

## Results
- Model reproduces RK4 solution for all 4 variables
- Paper-style figures: Training State, Regression, 3-Case Comparison, Error Histogram
- Shows ANN can solve coupled nonlinear systems without closed-form solution

## Tech Stack
Python • PyTorch • NumPy • Matplotlib • SciPy

## How to Run
```bash
pip install -r requirements.txt
python gapf_paper2_pytorch.py
python gapf_paper_style_figs.py
```

## Author
**Mustafa Kamal** — Co-author of original Symmetry paper, MPhil Applied Mathematics
[GitHub](https://github.com/Mustafa-awkum) | [LinkedIn](https://www.linkedin.com/in/mustafa-kamal-8b5a7124a/) | mustafa113226@gmail.com
