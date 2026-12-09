from pathlib import Path
import numpy as np
import pandas as pd
from scipy.optimize import linprog
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

OUT = Path(__file__).resolve().parent / 'results'
G = ['East', 'Central', 'West']
I = ['Virginia', 'Texas', 'Arizona', 'Washington']
H = np.arange(24)
E = (1000*.05 + 200*.40)/3.6e6  # kWh/request
POWER = np.array([5.,5.,4.,4.])
GPU = np.array([16,16,12,12])*3*3600
LAT = np.array([[15,45,75,90],[40,20,35,65],[85,55,25,30]])
DEMAND = np.tile([int(120000*m) for m in [.4,.3,.2,.2,.3,.5,.7,.9,1,1.1,1.2,1.2,1.1,1.1,1,1,.9,.9,.8,.7,.6,.5,.4,.4]], (3,1))
WB = np.array([15+4*H/24,22+7*H/24,24+9*H/24,8+3*H/24])
REF = 1.05+.005*WB
COLORS = ['#344633','#8da45c','#b68a4c','#7293a0']


def solve(pue, demand=DEMAND, power=POWER, gpu=GPU):
    # Solve each independent hourly LP; equivalent to the full 24-hour LP.
    a = np.zeros((3,4,24))
    eq = np.repeat(np.eye(3),4,axis=1)
    ub = np.tile(np.eye(4),(1,3))
    bounds = [(0,None) if l<=80 else (0,0) for l in LAT.ravel()]
    cap = np.minimum(power/E,gpu)
    for t in H:
        # Scale energy objective by E (positive constant) for numerical stability.
        c = np.tile(pue[:,t],3)
        r = linprog(c,A_ub=ub,b_ub=cap,A_eq=eq,b_eq=demand[:,t],bounds=bounds,method='highs')
        if not r.success: raise RuntimeError(f'Hour {t}: {r.message}')
        # Lexicographic tie-break: minimise request-weighted latency at optimal energy.
        s = linprog(LAT.ravel(),A_ub=ub,b_ub=cap,A_eq=np.vstack([eq,c]),b_eq=np.r_[demand[:,t],r.fun],bounds=bounds,method='highs')
        if not s.success: raise RuntimeError(f'Tie-break hour {t}: {s.message}')
        a[:,:,t] = s.x.reshape(3,4)
    q = a.sum(axis=0)
    assert np.allclose(a.sum(axis=1),demand,rtol=0,atol=.01)
    assert np.min(a)>=-1e-6 and np.max(np.abs(a[LAT>80]))<.01
    assert np.all(q*E<=power[:,None]+1e-6) and np.all(q<=gpu[:,None]+.01)
    return a


def main():
    allocation = solve(REF)
    routed_requests = allocation.sum(axis=0)
    it_energy = routed_requests * E
    facility_energy = it_energy * REF

    hourly = pd.DataFrame({
        'hour': np.tile(H, len(I)),
        'data_center': np.repeat(I, len(H)),
        'routed_requests': routed_requests.ravel(),
        'it_energy_kwh': it_energy.ravel(),
        'facility_energy_kwh': facility_energy.ravel(),
    })
    OUT.mkdir(parents=True, exist_ok=True)
    csv_path = OUT / 'reference_hourly.csv'
    hourly.to_csv(csv_path, index=False)

    fig, ax = plt.subplots(figsize=(9, 4))
    for site, energy, color in zip(I, facility_energy, COLORS):
        ax.plot(H, energy, label=site, color=color)
    ax.set(xlabel='Hour', ylabel='Facility energy (kWh)')
    ax.legend()
    fig.tight_layout()
    plot_path = OUT / 'reference_facility_energy.png'
    fig.savefig(plot_path, dpi=150)
    plt.close(fig)

    print(f'Reference scenario: {routed_requests.sum():,.0f} requests routed')
    print(f'Total facility energy: {facility_energy.sum():,.2f} kWh')
    print(f'Hourly results saved to {csv_path}')
    print(f'Energy plot saved to {plot_path}')


if __name__ == '__main__':
    main()
