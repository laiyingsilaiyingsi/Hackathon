"""Simple SIR epidemic model, integrated with scipy and plotted to sir.png."""

import matplotlib

matplotlib.use("Agg")  # render to file without needing a display

import matplotlib.pyplot as plt
import numpy as np
from scipy.integrate import odeint

# Parameters
N = 1000      # total population
beta = 0.3    # contact (infection) rate per day
gamma = 0.1   # recovery rate per day (mean infectious period = 10 days)
days = 160

# Initial conditions
I0 = 1
R0 = 0
S0 = N - I0 - R0


def deriv(y, t, N, beta, gamma):
    S, I, R = y
    dSdt = -beta * S * I / N
    dIdt = beta * S * I / N - gamma * I
    dRdt = gamma * I
    return dSdt, dIdt, dRdt


t = np.linspace(0, days, days + 1)
S, I, R = odeint(deriv, (S0, I0, R0), t, args=(N, beta, gamma)).T

fig, ax = plt.subplots(figsize=(8, 5))
ax.plot(t, S, label="Susceptible")
ax.plot(t, I, label="Infected")
ax.plot(t, R, label="Recovered")
ax.set_xlabel("Time (days)")
ax.set_ylabel("Number of people")
ax.set_title(f"SIR model (β={beta}, γ={gamma}, N={N})")
ax.set_xlim(0, days)
ax.set_ylim(0, N * 1.05)
ax.grid(True, alpha=0.3)
ax.legend()
fig.tight_layout()
fig.savefig("sir.png", dpi=150)

peak = int(np.argmax(I))
print(f"Peak infections: {I[peak]:.0f} on day {peak}")
print(f"Final: S={S[-1]:.0f}, I={I[-1]:.0f}, R={R[-1]:.0f}")
