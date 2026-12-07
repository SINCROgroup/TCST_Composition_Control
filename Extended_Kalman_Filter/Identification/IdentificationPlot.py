#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Created on Thu Jun 12 10:56:00 2025

@author: sarabrancato
"""


from numpy import genfromtxt
import numpy as np
import math
import random
import matplotlib.pyplot as plt
from matplotlib.ticker import MaxNLocator
from matplotlib.ticker import FormatStrFormatter

def ChiBio2(x,value,parameter,dt=1):
    mu1 =parameter[0]
    mu2= parameter[1]
    x_20 =parameter[2]
    value1= value[0]
    value2= value[1]
    #D_tot1 = np.linspace(0,0.02,8)
    #D_tot2 = np.linspace(0,0.02,8)
    x1_dot = mu1*x[0] - (value1+value2)*x[0];
    x2_dot = mu2*x[1] - value1*x[1] -value2*(x[1]-x_20);

    #INTEGRAZIONE
    x1_new = x[0] +  x1_dot*dt
    x2_new = x[1] +  x2_dot*dt

    if x1_new<0:
        x1_new =0
    if x2_new<0:
        x2_new =0
    x = [x1_new, x2_new]  
    return x

def Eval_OD(x0,Pump1,exp_time_min):
    OD = [x0[0]+x0[1]]
    mu1 = 0.021
    mu2= 0.011

    tau = 0.2149
    param_nom =[mu1,mu2,0]
    for i in range(len(Pump1)-1):
        dt = exp_time_min[i+1]-exp_time_min[i] 
        value = [Pump1[i+1]/tau,0]
        x = ChiBio2(x0,value,param_nom,dt)
        x0 =x
        OD.append(x0[0]+x0[1])
    return OD     
ymin = 0
ymax=0.1
tau = 0.2149


text_1 = "2023-06-22 (Collins)/2023-06-22 M0_data.csv"
data_chi1 = genfromtxt(text_1, delimiter=',', skip_header = 1)  


start = 0
fin =290
exp_time = data_chi1[start:,0]
exp_time = exp_time-exp_time[0];
exp_time_min = exp_time/60;


OD_av = data_chi1[start:fin,1] 
setpoint = data_chi1[start:fin,2]

Pump1 = data_chi1[start:fin,10]
Pump2 = data_chi1[start:fin,11]
start = 20

OD_model = Eval_OD(np.array([OD_av[start],0]), Pump1[start:],exp_time_min[start:])

fin = 200
J_Rmse = np.sqrt(np.mean((OD_model[:fin]- OD_av[start:fin+start])**2))

J = (OD_model[:fin]- OD_av[start:fin+start])/OD_av[start:fin+start]
J_Rmse_n = np.mean(np.sum(np.square(J)))

print(J_Rmse)
print(J_Rmse_n)

Pump1 =Pump1/tau
Pump2 =Pump2/tau
fig2, ax = plt.subplots(2, 1, gridspec_kw={'height_ratios': [2,1]})

fig2.tight_layout()
fig2.set_figwidth(9)
fig2.set_figheight(5)

ax[0].spines['bottom'].set_color('grey')
ax[0].spines['top'].set_color('grey') 
ax[0].spines['right'].set_color('grey')
ax[0].spines['left'].set_color('grey')

ax[1].spines['bottom'].set_color('grey')
ax[1].spines['top'].set_color('grey') 
ax[1].spines['right'].set_color('grey')
ax[1].spines['left'].set_color('grey')

# plot results
# First subplot
plt.subplot(2,1,1)
ax[0].plot(exp_time_min[start:], OD_av[start:],'blue', exp_time_min[start:], OD_model,'gray')
ax[0].tick_params(axis='both', labelsize=20)
ax[0].set_xlim([start, fin])
ax[0].set_ylim([0, 1.2])
ax[0].xaxis.set_major_locator(MaxNLocator(nbins=5))
#ax[0].xaxis.set_tick_params(labelbottom=False)
ax[0].yaxis.set_major_locator(MaxNLocator(nbins=2))

# Second subplot
plt.subplot(2, 1, 2)
ax[1].plot(exp_time_min[start:], Pump1[start:],'blue')
ax[1].tick_params(axis='both', labelsize=20)
ax[1].set_xlim([start, fin])
ax[1].set_ylim([ymin,ymax])
ax[1].tick_params(axis='both', labelsize=20)
ax[1].xaxis.set_major_locator(MaxNLocator(nbins=5))
ax[1].yaxis.set_major_locator(MaxNLocator(nbins=1))
ax[1].yaxis.set_major_formatter(FormatStrFormatter('%.2f'))

plt.tight_layout()
plt.savefig("Identificazione1.pdf", format='pdf', bbox_inches='tight')
plt.show()


text_1="2024-02-02 (Lugagne)/2024-02-02 M0_data.csv"
  
data_chi1 = genfromtxt(text_1, delimiter=',', skip_header = 1)  


start = 0
fin =start+300
exp_time = data_chi1[start:fin,0]
exp_time = exp_time-exp_time[0];
exp_time_min = exp_time/60;

OD_av = data_chi1[start:fin,1] 


setpoint = data_chi1[start:fin,2]

Pump1 = data_chi1[start:fin,10]
Pump2 = data_chi1[start:fin,11]
start = 20

OD_model = Eval_OD(np.array([0,OD_av[start]]), Pump1[start:],exp_time_min[start:])

fin = 200

J_Rmse = np.sqrt(np.mean((OD_model[:fin]- OD_av[start:fin+start])**2))

J = (OD_model[:fin]- OD_av[start:fin+start])/OD_av[start:fin+start]
J_Rmse_n = np.mean(np.sum(np.square(J)))

print(J_Rmse)
print(J_Rmse_n)
Pump1 =Pump1/tau
Pump2 =Pump2/tau
fig2, ax = plt.subplots(2, 1, gridspec_kw={'height_ratios': [2,1]})

fig2.tight_layout()
fig2.set_figwidth(9)
fig2.set_figheight(5)

ax[0].spines['bottom'].set_color('grey')
ax[0].spines['top'].set_color('grey') 
ax[0].spines['right'].set_color('grey')
ax[0].spines['left'].set_color('grey')

ax[1].spines['bottom'].set_color('grey')
ax[1].spines['top'].set_color('grey') 
ax[1].spines['right'].set_color('grey')
ax[1].spines['left'].set_color('grey')

# plot results
# First subplot
plt.subplot(2,1,1)
ax[0].plot(exp_time_min[start:], OD_av[start:],'blue', exp_time_min[start:], OD_model,'gray')
ax[0].tick_params(axis='both', labelsize=20)
ax[0].set_xlim([start, fin])
ax[0].set_ylim([0, 1.2])
ax[0].xaxis.set_major_locator(MaxNLocator(nbins=5))
#ax[0].xaxis.set_tick_params(labelbottom=False)
ax[0].yaxis.set_major_locator(MaxNLocator(nbins=2))

# Second subplot
plt.subplot(2, 1, 2)
ax[1].plot(exp_time_min[start:], Pump1[start:],'blue')
ax[1].set_xlim([start, fin])
ax[1].set_ylim([ymin,ymax])
ax[1].tick_params(axis='both', labelsize=20)
ax[1].xaxis.set_major_locator(MaxNLocator(nbins=5))
ax[1].yaxis.set_major_locator(MaxNLocator(nbins=1))
ax[1].yaxis.set_major_formatter(FormatStrFormatter('%.2f'))

plt.tight_layout()
plt.savefig("Identificazione2.pdf", format='pdf', bbox_inches='tight')
plt.show()


