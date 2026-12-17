#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Created on Thu Dec  3 11:20:49 2026

@author: alyakhalil
"""


###Q2 Motion of a particle through a fluid
import numpy as np
import matplotlib.pyplot as plt
from scipy.integrate import solve_ivp 
import pandas as pd
from scipy.optimize import least_squares
from scipy.optimize import fsolve

##Part (a): Fitting data
#Loading data
url = ("https://raw.githubusercontent.com/alya-khalil/pfd-cw/refs/heads/main/sphere_drag_reference_data.csv")
df = pd.read_csv(url)
Re = df["Re"].values
CD = df["Cd"].values

#Defining model 
def cd_model(Re,y):
    A, B, C, D, E = y
    return 24*(1+ A * Re**B) / Re + C / (1 + D / Re**E)

def residuals(y):
    return np.log(cd_model(Re,y)) - np.log(CD)

y0 = [0.15, 0.687, 0.42, 42500, 1.16]
lower = [0, 0, 0, 1, 0.1]
upper = [10, 2, 5, 1e7, 5]
    
fit = least_squares(residuals, y0, bounds = (lower, upper))

y = fit.x
print("A, B, C, D, E =", y)

#Fitted model
CD_fit = cd_model(Re, y)
rel_err = 100 * (CD_fit - CD )/ CD

#Fitted plot
plt.figure()
plt.loglog(Re, CD, 'o', ms=3, color='tab:red', label= 'Reference Data')
plt.loglog(Re, CD_fit, 'k-', color='tab:blue', label='Fitted model')
plt.xlabel('Re (-)')
plt.ylabel('Drag Coefficient, $C_D$ (-)')
plt.title('Fitted Drag Coefficient Model')
plt.legend()
plt.grid(True, which='both')    
plt.show()

##Metrics:

#R^2 (log)
ss_res = np.sum((np.log(CD) - np.log(CD_fit))**2)
ss_total = np.sum((np.log(CD) - np.log(CD).mean())**2)
r2 = 1 - ss_res / ss_total

#Mean and max relative error 
mean_rel = np.mean(np.abs(rel_err))
max_rel = np.max(np.abs(rel_err))

print("R^2", r2)
print("Mean absolute error (%)", np.mean(np.abs(rel_err)))
print("Max absolute error (%)", np.max(np.abs(rel_err)))

# Parity plot
plt.figure()
plt.loglog(CD, CD_fit, 'o', ms='3', color = 'black')
plt.loglog([CD.min(), CD.max()], [CD.min(), CD.max()], 'r')
plt.xlabel('$C_D$ data')
plt.ylabel('$C_D$ model')
plt.title ('Parity Plot')
plt.grid(True, which='both')

text = (f"$R^2$ (log) = {r2:.4f}\n"
        f"Mean |relative error| = {mean_rel:.2f} %\n"
        f"Max |relative error| = {max_rel:.2f} %")

plt.gca().text(
    0.05, 0.95, text,
    transform=plt.gca().transAxes,
    verticalalignment='top',
    bbox=dict(facecolor='white', alpha=0.8)
)
plt.show()

##Part (b): Equation of motion

#System properties: Glass bead in water at 20*C
rho_p = 2500     #kg m^-3
d_p = 1e-3       #m
rho_f = 998      #kg m^-3
mu = 1e-3        #Pa s
g = 9.81


A_p = (np.pi * d_p**2) / 4
V_p = 4/3 * np.pi* (d_p/2)**3
m_p = V_p * rho_p

#Defining function 

def dV_dt(t, V):
    Re = max(rho_f * abs(V[0])* d_p / mu, 1e-8) #stops Re being 0 at t=0
    CD = cd_model(Re, y)
    drag = 0.5 * CD * rho_f * A_p * V[0] * abs(V[0])
    return ((rho_p - rho_f) * V_p * g - drag) / m_p

t_eval = np.linspace(0,1,500)
sol = solve_ivp(dV_dt, t_span=[0,1], y0=[0], t_eval = t_eval, rtol=1e-8, atol=1e-10)

V = sol.y[0]
Re_t = rho_f * V * d_p / mu
Vt_num = V[-1]

print("Terminal velocity (numerical):", Vt_num, "m/s")
print("Terminal Reynolds number:", Re_t[-1])

#Plots 

plt.plot(sol.t, V)
plt.axhline(Vt_num, color='k', ls='--', label=f'$V_t$ = {Vt_num:.3f} m/s')
plt.xlabel('t (s)')
plt.ylabel('V (m/s)')
plt.legend()
plt.title('Particle Velocity vs Time')
plt.grid()
plt.show()

plt.plot(sol.t, Re_t)
plt.xlabel('t (s)')
plt.ylabel('Re (-)')
plt.title('Particle Reynolds Number vs Time')
plt.grid()
plt.show()

##Part (c): Steady state force balance check

def Vt_balance(V):
    V = abs(V[0])
    Re = rho_f * V * d_p / mu
    CD = cd_model(Re, y)
    return (rho_p - rho_f) * V_p * g -  0.5 * CD * rho_f * A_p * V**2

V0 = 0.1
Vt_bal = fsolve(Vt_balance, V0)
print("Terminal velocity (ss balance):", Vt_bal[0])

Vt_bal_err = 100 * abs(Vt_num - Vt_bal) / Vt_bal 
print("Terminal velocity relative error (balance compared with numerical)", Vt_bal_err[0])

##Part(d): Stokes law prediction of terminal velocity

d_p_range = np.logspace(-5, -2.5, 50)

Vt_stokes = (rho_p - rho_f) * g * d_p_range**2 / (18*mu)

Vt_ssbalance = []

for d in d_p_range:
    Ap = np.pi * d**2 / 4
    Vp = 4/3 * np.pi* (d/2)**3
    
    def balance(V):
        V = abs(V[0])
        Re = rho_f * V * d / mu
        CD = cd_model(Re, y)
        drag = 0.5 * CD * rho_f * Ap * V**2
        return ((rho_p - rho_f) * Vp * g - drag) 

    Vt_ssbalance.append(fsolve(balance, 1e-3)[0])

Vt_ssbalance =np.array(Vt_ssbalance)
Vt_stokes_err = 100 * abs(Vt_stokes - Vt_ssbalance) / Vt_ssbalance 

print("Terminal velocity (stokes):", Vt_stokes)
print("Terminal velocity relative error (stokes compared to bal) ", Vt_stokes_err)

Re_terms = rho_f * Vt_ssbalance * d_p_range / mu

fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11, 4))


ax1.loglog(d_p_range*1e3, Vt_stokes, '--', color='tab:red', label="Stokes law")
ax1.loglog(d_p_range*1e3, Vt_ssbalance, '-', color='tab:blue', label="Fitted model")
ax1.set_xlabel('Particle diameter (mm)')
ax1.set_ylabel('Terminal velocity (m/s)')
ax1.set_title('(a) Terminal velocity vs diameter')
ax1.legend(); ax1.grid(True, which='both')

ax2.loglog(Re_terms, Vt_stokes_err, '--', color='tab:blue')
ax2.set_xlabel('Reynolds number (-)')
ax2.set_ylabel('Relative error in $V_t$ (%)')
ax2.set_title("(b) Stokes' error vs Reynolds number")
ax2.grid(True, which='both')

plt.tight_layout()
plt.show()

##Part (e): Effect of particle diameter and particle-to-fluid density 

def run(d, rho_p):
    Ap = np.pi * d**2 / 4
    Vp = 4/3 * np.pi* (d/2)**3
    mp = rho_p * Vp
    
    #Terminal velocity from force balance
    def balance(V):
        V = abs(V[0])
        Re = rho_f * V * d / mu
        CD = cd_model(Re, y)
        drag = 0.5 * CD * rho_f * Ap * V**2
        return ((rho_p - rho_f) * Vp * g - drag) 
    Vt = fsolve(balance, (rho_p - rho_f) * g * d**2 / (18 * mu))[0]
    
    #Numerical solution terminated when V is 99% of Vt
    def dV_dt(t, V):
        Re = max(rho_f * abs(V[0])* d / mu, 1e-8) 
        CD = cd_model(Re, y)
        drag = 0.5 * CD * rho_f * Ap * V[0] * abs(V[0])
        return ((rho_p - rho_f) * Vp * g - drag) / mp
    
    def stop(t,V): 
        return V[0] - 0.99 * Vt
    stop.terminal = True
    
    
    sol = solve_ivp(dV_dt, [0,500], [0], events=stop, rtol=1e-8, atol=1e-10)
    t99 = sol.t_events[0][0] if len(sol.t_events[0]) > 0 else np.nan
    return Vt, t99


d_p_range = np.logspace(-5, -2.5, 50)  
res1 = np.array([run(d, 2500) for d in d_p_range])

rhoratio_range = np.linspace(1.1, 10, 50)
res2 = np.array([run(1e-3, r*rho_f) for r in rhoratio_range])

#Plots
fig, ax = plt.subplots(1, 2, figsize=(12, 5))

ax[0].loglog(d_p_range*1e3, res1[:,0], label='$V_t$')
ax[0].set(xlabel='Particle diameter (mm)',
          ylabel='$V_t$ (m/s)',
          title='(a) Effect of Particle Diameter')

ax0b = ax[0].twinx()
ax0b.loglog(d_p_range*1e3, res1[:,1], '--', color='tab:red', label='$t_{99}$')
ax0b.set_ylabel('$t_{99}$ (s)')

ax[1].plot(rhoratio_range, res2[:,0], label='$V_t$')
ax[1].set(xlabel=r'$\rho_p/\rho_f$',
          ylabel='$V_t$ (m/s)',
          title='(b) Effect of Density Ratio')

ax1b = ax[1].twinx()
ax1b.plot(rhoratio_range, res2[:,1], '--', color='tab:red', label='$t_{99}$')
ax1b.set_ylabel('$t_{99}$ (s)')

for a in ax:
    a.grid(True, which='both')

for a, b in [(ax[0], ax0b), (ax[1], ax1b)]:
    lines = a.get_lines() + b.get_lines()
    a.legend(lines, [line.get_label() for line in lines], loc='best')

plt.tight_layout()
plt.show()










   


















