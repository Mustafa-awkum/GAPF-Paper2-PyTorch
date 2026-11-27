# GAPF Model - Paper 2 - PyTorch

Reproduction of Kamal et al. (2023), Symmetry - Machine learning strategy for global warming impact on marine ecosystems.

**Model - GAPF, Eq.(1): 4 coupled ODEs**
- W(t) = Greenhouse Gases
- X(t) = Atmospheric Temperature
- Y(t) = Plankton
- Z(t) = Fish

dW/dt = n1*W + D1*Z*W - D2*Y*W - D3*X
dX/dt = n2*X + psi1*W*X - psi2*Y*X
dY/dt = n3*Y*(1-Y/A1) + chi1*Y - chi2*Y*X - chi3*Z*Y - chi4*W*Y
dZ/dt = n4*Z*(1-Z/A2) + beta1*Y*Z - beta2*Z/(alpha+W) - beta3*X*Z

**Method:** RK4 in PyTorch workflow - 1251 points, t in [0,50], step 0.04, 70% train / 15% validation / 15% test. MLP 1-80-4, Sigmoid, Adam. Previously done in Mathematica + MATLAB nftool (RP-LMS), now reproduced in Python / PyTorch.

**Scenario 1, Cases:** Delta2 = 0.00101, 0.00108, 0.00114 (Table 3)

**Note on ICs:** Paper gives W0>0, X0>0, Y0>=0, Z0>=0 but no numeric values. This reproduction uses W0=1, X0=1, Y0=100, Z0=10. Change one line if exact ICs are known.

**Note on Training State:** In PyTorch/Adam there is no LM Mu. Gradient is true gradient norm, Mu is shown as Learning Rate analogue, Validation Checks are counted without early stopping.

## How to run
```
pip install -r requirements.txt
python Gapf-Paper-Style-Figs.py
python gapf_fig10_regression.py
```

## Results

### Fig.16 style - Comparison, 3 Cases + Absolute Error
[Fig16](paper_fig16_comparison_3cases.png)

### Fig.10 style - Regression, Y and Z, Training / Validation / Test / All
[Fig10](paper_fig10_regression.png)

### Error Histogram - 20 bins, Stacked Train/Val/Test, Zero Error
[Error Hist](paper_error_histogram.png)

### Fig.8 style - Training State: Gradient, Mu, Validation Checks
[Fig8](paper_fig8_training_state.png)
