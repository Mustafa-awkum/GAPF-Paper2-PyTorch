# Paper 2 - Fig.10 STYLE Regression Plot - MATLAB nftool style
# For Y(t) and Z(t), Case 2 (Delta2 = 0.00108, Scenario 1 Case 2)
# Layout like paper Fig.10:
# (a) Y(t): 2x2 = Training, Validation, Test, All
# (b) Z(t): 2x2 = Training, Validation, Test, All
# Each panel: Data dots + Fit line + Y=T line, R value, Output = m*Target + b

import numpy as np
import torch
import torch.nn as nn
import matplotlib.pyplot as plt

torch.manual_seed(0); np.random.seed(0)
plt.rcParams['font.size']=9; plt.rcParams['axes.grid']=True
plt.rcParams['grid.alpha']=0.3; plt.rcParams['grid.linestyle']='--'
plt.rcParams['figure.dpi']=150; plt.rcParams['savefig.dpi']=300; plt.rcParams['savefig.bbox']='tight'

BASE = dict(n1=0.00095, n2=0.099, n3=0.00225, n4=0.0002/1000,
  D1=0.0029, D2=0.00108, D3=1e-6,  # Case 2
  chi1=0.0011, chi2=0.00001, chi3=0.0031, chi4=10.1e-6,
  psi1=0.00025, psi2=0.00565, beta1=175e-6/1000, beta2=190e-6/1000, beta3=6.1e-7,
  alpha=0.01, A1=1e6, A2=1e4)
IC = np.array([1.0, 1.0, 100.0, 10.0])

def rhs(t, s):
    W,X,Y,Z = s
    dW = BASE['n1']*W + BASE['D1']*Z*W - BASE['D2']*Y*W - BASE['D3']*X
    dX = BASE['n2']*X + BASE['psi1']*W*X - BASE['psi2']*Y*X
    dY = BASE['n3']*Y*(1-Y/BASE['A1']) + BASE['chi1']*Y - BASE['chi2']*Y*X - BASE['chi3']*Z*Y - BASE['chi4']*W*Y
    dZ = BASE['n4']*Z*(1-Z/BASE['A2']) + BASE['beta1']*Y*Z - BASE['beta2']*Z/(BASE['alpha']+W) - BASE['beta3']*X*Z
    return np.array([dW,dX,dY,dZ])

t_all = np.linspace(0,50,1251); h=0.04
S = np.zeros((1251,4)); S[0]=IC
for i in range(1250):
    s=S[i]; k1=rhs(t_all[i],s); k2=rhs(t_all[i]+h/2,s+h*k1/2)
    k3=rhs(t_all[i]+h/2,s+h*k2/2); k4=rhs(t_all[i]+h,s+h*k3)
    S[i+1]=s+(h/6)*(k1+2*k2+2*k3+k4)
print("RK4 done")

t_norm = (t_all/50.0).reshape(-1,1)
mean = S[:875].mean(axis=0); std = S[:875].std(axis=0); std[std==0]=1
Sn = (S-mean)/std
Xtr=torch.tensor(t_norm[:875],dtype=torch.float32); Ytr=torch.tensor(Sn[:875],dtype=torch.float32)
Xa=torch.tensor(t_norm,dtype=torch.float32)
model = nn.Sequential(nn.Linear(1,80), nn.Sigmoid(), nn.Linear(80,80), nn.Sigmoid(), nn.Linear(80,4))
opt=torch.optim.Adam(model.parameters(), lr=0.005)
loss_fn=nn.MSELoss()
for epoch in range(2000):
    model.train(); opt.zero_grad(); loss=loss_fn(model(Xtr),Ytr); loss.backward(); opt.step()
    if (epoch+1)%500==0: print(f"Epoch {epoch+1}, MSE={loss.item():.2e}")
model.eval()
with torch.no_grad(): pred_n = model(Xa).numpy()
pred = pred_n*std+mean

def plot_regression_panel(ax, target, output, title, color_data='black'):
    # Fit: Output = m*Target + b, R = correlation
    m,b = np.polyfit(target, output, 1)
    R = np.corrcoef(target, output)[0,1]
    lo, hi = min(target.min(), output.min()), max(target.max(), output.max())
    xs = np.linspace(lo, hi, 100)
    ax.scatter(target, output, c=color_data, s=12, alpha=0.7, label='Data', edgecolors='white', linewidths=0.3)
    ax.plot(xs, m*xs+b, color='#0072BD', linewidth=2, label='Fit')
    ax.plot(xs, xs, color='#D95319', linewidth=1.5, linestyle='--', label='Y = T')
    ax.set_title(f"{title}: R={R:.4f}", fontweight='bold', fontsize=11)
    # Equation on top-left like MATLAB: Output = 1*Target + ...
    ax.text(0.05, 0.92, f"Output = {m:.2f}*Target + {b:.2e}", transform=ax.transAxes, fontsize=8,
            bbox=dict(facecolor='white', edgecolor='gray', alpha=0.9))
    ax.set_xlabel('Target'); ax.set_ylabel('Output'); ax.legend(fontsize=8, loc='lower right')

# Figure like Paper Fig.10: (a) Y(t) 2x2, (b) Z(t) 2x2
fig = plt.figure(figsize=(13,11))
splits = [('Training', slice(0,875)), ('Validation', slice(875,1063)), ('Test', slice(1063,None)), ('All', slice(None))]
# Y(t) is index 2, Z(t) is index 3
for var_idx, var_name, start_row in [(2,'Y(t)',0),(3,'Z(t)',2)]:
    for j,(sname, sl) in enumerate(splits):
        ax = fig.add_subplot(4,2, start_row*2 + j + 1) if False else None
# Simpler: use gridspec 2 rows (Y, Z) each with 2x2 inside via subfigures
fig2 = plt.figure(figsize=(14,10))
# Use subplot2grid: Y on top half, Z on bottom half
for var_i, (var_idx, var_name) in enumerate([(2,'Y(t)'), (3,'Z(t)')]):
    for j,(sname, sl) in enumerate(splits):
        row = var_i*2 + (j//2); col = j%2
        ax = plt.subplot2grid((4,2), (row, col), fig=fig2)
        plot_regression_panel(ax, S[sl,var_idx], pred[sl,var_idx], sname)
        if j==0: ax.set_ylabel(f"{var_name}\nOutput")
fig2.suptitle('Regression - Y(t) Aquatic Population (top, a) and Z(t) Fish Population (bottom, b) - Case 2', fontweight='bold', fontsize=13)
fig2.tight_layout(rect=[0,0,1,0.96])
fig2.savefig('paper_fig10_regression.png')
plt.close()
print("Done! Saved paper_fig10_regression.png")
print("Check R values - in paper R=1, in PyTorch R should be ~0.99-1.0 if fit is good")
