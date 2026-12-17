#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Created on Fri Nov 27 13:43:34 2026

@author: alyakhalil
"""

###Q1 Compressible Flow With Friction

import numpy as np
import matplotlib.pyplot as plt
from scipy.integrate import solve_ivp 

#Given data
P1 = 500e3       #Pa
T1 = 300         #K
D = 0.05         #m
mdot = 0.20      #kg s^-1
fD = 0.020       #(-)
R = 287          # J kg^-1 K^-1
k = 1.4          #(-)
A = (np.pi * D**2) / 4

##Part(a and b): Numerical model

#Inlet properties
rho_1 = P1 / (R * T1)
V_1 = mdot / (rho_1 * A)
M1 = V_1 / np.sqrt(k * R * T1)

#Defining ODE and solving 
def dM2_dx(x, M2):
    return fD / D * k * M2**2 * (1 + M2 * (k - 1) / 2) / (1 - M2)

#Stop at M=0.9999
def choked(x, M2):
    return M2[0]-0.9999
choked.terminal = True

sol = solve_ivp(dM2_dx, t_span=[0, 1e6], y0=[M1**2], events=choked, dense_output=True, rtol=1e-8, atol=1e-10)
    
Lmax_num = sol.t[-1]

#Properties along the pipe
x = np.linspace(0, Lmax_num, 500)
M2 = sol.sol(x)[0]
M = np.sqrt(M2)
T0 = T1 * (1 + (k - 1) / 2 * M1**2)
T = T0 / (1 + (k - 1) / 2 * M2)
V = M * np.sqrt(k * R * T)
rho = mdot / (V * A)
P = rho * R * T

# Inlet vs exit values - check
print(f"Lmax = {Lmax_num:.6f} m")
for name, arr in zip(["p (kPa)", "T (K)", "rho (kg/m3)", "V (m/s)", "M"], [P/1e3, T, rho, V, M]):
    print(f"{name:8s} inlet = {arr[0]:9.4f}   exit = {arr[-1]:9.4f}   ratio = {arr[-1]/arr[0]:.3f}")

# Plots
fig, ax = plt.subplots(2, 2, figsize=(12, 6))

ax[0,0].plot(x, P/1e3)
ax[0,0].set_xlabel("x (m)")
ax[0,0].set_ylabel("P (kPa)")
ax[0,0].grid()

ax[0,1].plot(x, T)
ax[0,1].set_xlabel("x (m)")
ax[0,1].set_ylabel("T (K)")
ax[0,1].grid()

ax[1,0].plot(x, rho)
ax[1,0].set_xlabel("x (m)")
ax[1,0].set_ylabel(r"$\rho$ (kg/m$^3$)")
ax[1,0].grid()

ax[1,1].plot(x, V, color="tab:blue", label="V (m/s)")
ax2 = ax[1,1].twinx()
ax2.plot(x, M, color="tab:red", label="M [-]")

ax[1,1].set_xlabel("x (m)")
ax[1,1].set_ylabel("V (m/s)", color="tab:blue")
ax2.set_ylabel("M [-]", color="tab:red")
ax[1,1].grid()

ax[0,0].set_title("(a) Pressure vs Time")
ax[0,1].set_title("(b) Temperature vs Time")
ax[1,0].set_title("(c) Density vs Time")
ax[1,1].set_title("(d) Velocity and Mach Number vs Time")

plt.tight_layout()
plt.show()


##Part (c): Fanno flow check of Lmax
fLmax_D = (1 - M1**2)/ (k * M1**2) + (k + 1)/ (2*k) * np.log((k + 1) * M1**2 / (2 * (1+ (k-1) /2 * M1**2)))
Lmax_fanno = (fLmax_D * D)/ fD
fanno_err = (Lmax_num - Lmax_fanno)/Lmax_fanno*100
print(f"Numerical Lmax = {Lmax_num:.5f} m")
print(f"Fanno Lmax = {Lmax_fanno:.5f} m")
print(f"Error = {fanno_err:.2e} %")

##Part (d): Effect of mass flow on Lmax
Lmaxs_num =[]
mdots = np.linspace(0.5, 3.8, 50)

for m in mdots:
    M1_i =  m / (rho_1 * A)/ np.sqrt(k * R * T1)
    sol = solve_ivp(dM2_dx, t_span=[0, 1e6], y0=[M1_i**2], events=choked, dense_output=True, rtol=1e-8, atol=1e-10)
    Lmaxs_num.append(sol.t[-1])
    
Lmaxs_fanno = []

for m in mdots:
    M1_i =  m / (rho_1 * A)/ np.sqrt(k * R * T1)
    Lmaxs_fanno.append((((1 - M1_i**2)/ (k * M1_i**2) + (k + 1)/ (2*k) * np.log((k + 1) * M1_i**2 / (2 * (1+ (k-1) /2 * M1_i**2)))) * D/fD)) 
          
plt.plot(mdots, Lmaxs_fanno,'k', color='tab:blue', label = 'Fanno' )  
plt.plot(mdots, Lmaxs_num,'o', ms='3',color='tab:red', label = 'Numerical' )
plt.yscale('log')
plt.xlabel("Mass flow rate (kg/s)")
plt.ylabel("$L_{max}$ (m)")
plt.title('Effect of Mass Flow Rate on $L_{max}$')
plt.legend()
plt.grid()
plt.show()


#Inlet choke occurs at mdot of:
mdot_choke = rho_1 * A * np.sqrt(k * R * T1)
print(f"mdot at M1 = 1: {mdot_choke:.3f} kg/s")

##Part (e): Constant density approximation
sol_const = solve_ivp(dM2_dx, t_span=[0,1e6], y0=[M1**2], events=choked, dense_output=True, rtol=1e-8, atol=1e-10)
L = np.linspace(0.01,1, 300)*sol_const.t[-1]
M2_L = sol_const.sol(L)[0]


dp_comp = 1 - M1 / np.sqrt(M2_L) * np.sqrt((1 + (k - 1) / 2 * M1**2) / (1 + (k - 1) / 2 * M2_L))
dp_const = fD * L / D * k * M1**2 / 2

err_const = abs(dp_const - dp_comp) / dp_comp * 100

L_5 = L[np.argmax(err_const > 5)]
print(f"Error exceeds 5% at L = {L_5:.1f} m ({L_5/Lmax_num*100:.1f}% of Lmax)")


plt.semilogx(L, err_const)
plt.axhline(5, color='k', ls='--', label='5% criterion')
plt.xlabel("L (m)")
plt.ylabel("Pressure-drop error (%)")
plt.title('Pressure Drop Error vs Length')
plt.legend()
plt.grid()
plt.show()




