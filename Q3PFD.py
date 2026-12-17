#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Created on Thu Dec  3 22:38:34 2026

@author: alyakhalil
"""

import numpy as np
import matplotlib.pyplot as plt
from scipy.integrate import solve_ivp 
import pandas as pd
from scipy.optimize import fsolve
from scipy.optimize import curve_fit

###Q3 Flow of a non-Newtonian fluid through a pipe 

##Part (a): Fitting models

#Loading data

url = ("https://raw.githubusercontent.com/alya-khalil/pfd-cw/refs/heads/main/Rheological_data/NaCl_0_XG/flow_data.csv")
df = pd.read_csv(url, skiprows = 1)

g_dot = df.iloc[:, 0].values
mu = df.iloc[:, 2].values

#Fitting power law model
def power(g_dot, K, n_p):
    return K * g_dot**(n_p-1)

popt_p, pcov_p = curve_fit(power, g_dot, mu, sigma=mu)
K, n_p = popt_p

print("K =", K)
print("n_p =", n_p)

#Fitting carreau model
def carreau(g_dot, mu_inf, mu_0, lam,  n_c):
    return mu_inf + (mu_0 - mu_inf) * (1 + (lam * g_dot)**2)**((n_c-1)/2)


mu_inf_i = mu[np.argmax(g_dot)]                  #mu at highest shear rate in data
mu_0_i = mu[np.argmin(g_dot)]                    #mu at lowest shear rate in data
lam_i = 8
n_c_i = 0.3 

p0 = [mu_inf_i, mu_0_i, lam_i, n_c_i]
bounds = ([0, 0, 0, 0], [np.inf, np.inf, np.inf, 1])   #all parameters positive, 0<n<1

popt_c, pcov_c = curve_fit(carreau, g_dot, mu, sigma=mu, p0=p0, bounds=bounds)
mu_inf, mu_0, lam, n_c = popt_c

print("mu_inf =", mu_inf)
print("mu_0 =", mu_0)
print("lamda =",lam)
print("n_c =", n_c)

#Error and plotting.  #print R^2 on plots
mu_p = power(g_dot, K, n_p)
mu_c = carreau(g_dot, mu_inf, mu_0, lam, n_c)

ss_total = np.sum((np.log(mu) - np.log(mu).mean())**2)

ss_res_p = np.sum((np.log(mu) - np.log(mu_p))**2)
ss_res_c = np.sum((np.log(mu) - np.log(mu_c))**2)

r2_p = 1 - ss_res_p / ss_total
r2_c = 1 - ss_res_c / ss_total

mre_p = np.mean(abs(mu_p - mu) / mu) * 100
mre_c = np.mean(abs(mu_c - mu) / mu) * 100

print("R2 power law=", r2_p)
print("R2 carreau=", r2_c)
print("MRE power law=", mre_p)
print("MRE carreau=", mre_c)

g = np.logspace(-3, 4, 500)
plt.loglog(g_dot, mu, 'o', ms=2, color='grey', label='Data')
plt.loglog(g, power(g, K, n_p), '--', color='tab:red',label='Power law')
plt.loglog(g, carreau(g, mu_inf, mu_0, lam, n_c), '--', color='tab:blue', label='Carreau model')
plt.xlabel('Shear rate (1/s)')
plt.ylabel('Viscosity (Pa·s)')
plt.title('Viscosity vs Shear Rate')
plt.legend()
plt.grid(True, which='both')
plt.show()


##Part (b): Shear stress, shear rate, viscosity and velocity profiles

R = 5e-3           #m
L = 1              #m
delta_P = 50e3     #Pa


#Shear stress profile
r = np.linspace(0, R, 500)
tau_rz = (r / 2) * (abs(-delta_P / L))     #negative sign

#Power law shear rate
gdot_p = (tau_rz / K)**(1/n_p)

#Carreau shear rate 
def mu_carreau(g):
    return carreau(g, mu_inf, mu_0, lam, n_c)

def shear_rate_c(tau_rz_i):
    if tau_rz_i ==0:
        return 0.0
    return fsolve(lambda g: mu_carreau(g[0]) * g[0] - tau_rz_i, [1.0])[0]

gdot_c = np.array([shear_rate_c(t) for t in tau_rz])

#Viscosity

mu_p = tau_rz[1:] / gdot_p[1:]
mu_c = tau_rz[1:] / gdot_c[1:]

#Velocity
def dVdr_p(r_i, V):
    return -np.interp(r_i, r, gdot_p)

def dVdr_c(r_i, V):
    return -np.interp(r_i, r, gdot_c)

sol_p = solve_ivp(dVdr_p, [R,0], [0], t_eval=r[::-1])
sol_c = solve_ivp(dVdr_c, [R,0], [0], t_eval=r[::-1])

V_p = sol_p.y[0][::-1]
V_c = sol_c.y[0][::-1]

print('tau_rz at wall=', tau_rz[-1], 'Pa')
print("V at wall:", V_p[-1], V_c[-1])
print("V at centre:", V_p[0], V_c[0])


fig, ax = plt.subplots(2, 2, figsize=(10, 8))

ax[0,0].plot(r, tau_rz, 'k--', label='Power law and Carreau model')
ax[0,0].set(xlabel='r (m)', ylabel='Shear stress (Pa)',
            title='(a) Shear Stress vs Radial Distance')
ax[0,0].legend()

ax[0,1].plot(r, gdot_p, '--', color='tab:red',label='Power law')
ax[0,1].plot(r, gdot_c, '--', color='tab:blue', label='Carreau model')
ax[0,1].set(xlabel='r (m)', ylabel='Shear rate (1/s)',
            title='(b) Shear Rate vs Radial Distance')
ax[0,1].legend()


ax[1,0].semilogy(r[1:], mu_p, '--', color='tab:red', label='Power law')
ax[1,0].semilogy(r[1:], mu_c, '--', color='tab:blue', label='Carreau model')
ax[1,0].set(xlabel='r (m)', ylabel='Apparent viscosity (Pa·s)',
            title='(c) Apparent Viscosity vs Radial Distance')
ax[1,0].legend()

ax[1,1].plot(r, V_p, '--', color='tab:red', label='Power law')
ax[1,1].plot(r, V_c, '--', color='tab:blue',label='Carreau model')
ax[1,1].set(xlabel='r (m)', ylabel='Velocity (m/s)',
            title='(d) Velocity vs Radial Distance')
ax[1,1].legend()

for a in ax.flat:
    a.grid(True)

plt.tight_layout()
plt.show()

##Part (c): Volumetric flow rate 

#Volumetric flow rate
Q_p = 2 * np.pi * np.trapezoid(V_p * r, r)
Q_c = 2 * np.pi * np.trapezoid(V_c * r, r)

print("Power law flow rate:", Q_p, "(m^3/s)")
print("Carreau model flow rate:", Q_c, "(m^3/s)")

Q_err = abs(Q_p - Q_c) / Q_c * 100
print('Q error:', Q_err)

#Range of shear rates in pipe vs original data

print("Shear rate data range:", g_dot.min(), "-", g_dot.max(), "1/s")
print("Shear rate pipe range (Power law):",gdot_p.min(), "-", gdot_p.max(), "1/s" )
print("Shear rate pipe range (Carreau model):",gdot_c.min(), "-", gdot_c.max(), "1/s" )


##Part (d): Relationship between pressure drop and volumetric flowrate

deltap_range = np.linspace(5e3, 100e3, 50)

Q_p = []
Q_c = []

for dp in deltap_range:
    
    tau_rz = (r / 2) * (abs(-dp / L))  
    
    gdot_p = (tau_rz / K)**(1/n_p)
    gdot_c = np.array([shear_rate_c(t) for t in tau_rz])

    sol_p = solve_ivp(dVdr_p, [R,0], [0], t_eval=r[::-1])
    sol_c = solve_ivp(dVdr_c, [R,0], [0], t_eval=r[::-1])

    V_p = sol_p.y[0][::-1]
    V_c = sol_c.y[0][::-1]

    Q_p.append(2 * np.pi * np.trapezoid(V_p * r, r))
    Q_c.append(2 * np.pi * np.trapezoid(V_c * r, r))
  
Q_p = np.array(Q_p)
Q_c = np.array(Q_c)

Q_err = abs(Q_p - Q_c) / Q_c * 100

#Max difference
maxerr = np.argmax(Q_err)

print("Maximum % difference:", Q_err[maxerr], "%")
print("At pressure drop:", deltap_range[maxerr]/1000, "kPa")


plt.figure()
plt.plot(deltap_range/1000, Q_p, '--', color='tab:red', label='Power law')
plt.plot(deltap_range/1000, Q_c, '--', color='tab:blue', label='Carreau model')
plt.xlabel('Pressure drop (kPa)')
plt.ylabel('Volumetric flow rate (m$^3$/s)')
plt.title('Volumetric Flow Rate vs Pressure Drop')
plt.legend()
plt.grid()
plt.show()

plt.figure()
plt.plot(deltap_range/1000, Q_err, 'k--')
plt.xlabel('Pressure drop (kPa)')
plt.ylabel('Percentage difference (%)')
plt.title('Difference Between Rheological Models')
plt.grid()
plt.show()