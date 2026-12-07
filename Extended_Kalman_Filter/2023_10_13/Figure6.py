#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Created on Thu Nov  2 11:45:02 2023

@author: sarabrancato
"""

from numpy import genfromtxt
import numpy as np
import math
import random
import matplotlib.pyplot as plt
from matplotlib.ticker import MaxNLocator
from matplotlib.ticker import FormatStrFormatter


def ChiBio2(x,value,parameter,dt=0.1):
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


data_r1 ="/2023-10-13 M0_data_recovery"

lugagne_percentage = np.array([55, 53.0, 53.3, 53.5, 53.5, 52.0, 50.4, 46, 40, 36.6])/100
collins_percentage = 1- lugagne_percentage
fin = 93
step = 10
all_data = genfromtxt(data_r1, delimiter=',', skip_header = 1)
start = 0

exp_time = all_data[start:fin,0]
exp_time = exp_time-exp_time[0];
exp_time_min = exp_time/60;

OD_measure = all_data[start:fin,1]
setpoint = all_data[start:fin,2]
Temp_set = all_data[start:fin,4]
Temp = all_data[start:fin,8]
Pump1 = all_data[start:fin,10]
Pump2 = all_data[start:fin,11]
Pump3 =all_data[start:fin,12]

x_tot1 = []
x_tot2 = []
ratio = []
x0_1 = all_data[0,1]*(1-(55/100))
x0 = [x0_1,all_data[0,1]-x0_1]
print(x0)
x_tot1.append(x0[0])
x_tot2.append(x0[1])
ratio.append(x0[0]/x0[1])


mu1 = 0.021
mu2= 0.011
tau = 0.2149


A = np.array([[mu1, 0], [0, mu2]])

H = np.array([[1,1]])
p_ga=  np.array([1e-05, 5.122060785293579, 0.07167219066619873])#[1e-05, 1.089070453643799, 0.001])#9690549468994142])#[0.0009999971675872803, 2.5075, 0.0010000944137573242])##np.array([0.003522693298339844, 0.03301153414916992, 0.09598240101623536])
Q = np.eye(2)*p_ga[0]
R = p_ga[1]
P = np.eye(2)*p_ga[2]
x0_stima = x0  
x_stima_tot1= []
x_stima_tot2= []
ratio_stima = []
x_stima_tot1.append(x0_stima[0])
x_stima_tot2.append(x0_stima[1])
ratio_stima.append(x0_stima[1]/x0_stima[0])
N = fin

OD_0 = OD_measure[0]

integr = 0
integr2=0
D1_tot = [Pump1[0]]
D2_tot = [0.0]


OD =OD_measure[0:fin:10]#, OD_measure[-1])
lugagne_p = np.multiply(lugagne_percentage,OD)
collins_p = np.multiply(collins_percentage,OD) 
ratio_facs = np.divide(lugagne_p,collins_p)

k = 0
J=0
Kalman_Gain = []
for i in range(int(N)-1):
    dt = exp_time_min[i+1]-exp_time_min[i] 
    x_20 = 0#x_20_tot[i]
    #print(x_20)
    B0 = np.array([[0, 0], [0, x_20]])
    parameter = np.array([mu1,mu2,x_20])
    #Chose Action
    D1 = Pump1[i]
    D2 =0
    D1_tot.append(D1)
    D2_tot.append(D2)

    value = [D1/tau, D2/tau]
    F = np.array([[mu1 -(value[0]+value[1]), 0], [0, mu2-(value[0]+value[1])]])
    #Predict
    x_dot = np.dot(A,x0_stima) + np.dot(-1*np.array([[x0_stima[0], x0_stima[0]],[x0_stima[1],x0_stima[1]]]),value) + np.dot(B0,value)
    x_stima = x0_stima + x_dot*dt

    P_dot = np.dot(F, P)+ np.dot(P,F.T) + Q
    P = P + P_dot*dt

    x_stima_tot1.append(x_stima[0])
    x_stima_tot2.append(x_stima[1])
    ratio_stima.append(x_stima[1]/x_stima[0])
    #Measure
    x = ChiBio2(x0,value,parameter,dt)
    measure_fake = x[0] +x[1]
    measure = OD_measure[i+1] 
    OD_0 = measure
    x_tot1.append(x[0])
    x_tot2.append(x[1])
    ratio.append(x[1]/x[0])
    x0 =x
    if abs(x0_stima[0]-x_stima[0])>0.15:
   
        P = np.eye(2)*p_ga[2]
        
    if abs(x0_stima[1]-x_stima[1])>0.15:
        
        P = np.eye(2)*p_ga[2]
    
        
    if (abs(x0_stima[0]-x_stima[0])>0.15  and D1<0.01) or  abs(measure_fake-measure)>0.15:
        
        P = np.eye(2)*p_ga[2]
        
    if (abs(x0_stima[1]-x_stima[1])>0.15  and D1<0.01) or  abs(measure_fake-measure)>0.15:

        P = np.eye(2)*p_ga[2]
        
    if x0_stima[0]<0:
        x0_stima[0] = 0
    if x0_stima[1]<0:
        x0_stima[1] = 0 
    
    y = measure - np.dot(H, x0_stima)
    S = R + np.dot(np.dot(H,P),H.T)
    K =np.dot( np.dot(P, H.T),  np.linalg.inv(S))
    Kalman_Gain.append(K)
    x0_stima = x_stima + np.dot(K, y)
    I = np.eye(2)
    P = np.dot(I - np.dot(K, H), P)    
    
    if (i+1)%step ==0:

        J = J + ((collins_p[k] -x_stima[0])/collins_p[k])**2 + ((lugagne_p[k] -x_stima[1])/lugagne_p[k])**2  
        k = k+1   

        	
t = np.linspace(0, N,1+int(N/dt))
print(J)

print('MSE X1')
print(np.square(x_stima_tot1[0:fin:10]- collins_p).mean())
print('MSE X2')
print(np.square(x_stima_tot2[0:fin:10]- lugagne_p).mean())



#define subplots
fig1, ax = plt.subplots(3, 1, gridspec_kw={'height_ratios': [3,3,3]})
fig1.tight_layout()
fig1.set_figwidth(7)
fig1.set_figheight(5)

ax[0].spines['bottom'].set_color('grey')
ax[0].spines['top'].set_color('grey') 
ax[0].spines['right'].set_color('grey')
ax[0].spines['left'].set_color('grey')

ax[1].spines['bottom'].set_color('grey')
ax[1].spines['top'].set_color('grey') 
ax[1].spines['right'].set_color('grey')
ax[1].spines['left'].set_color('grey')


ax[2].spines['bottom'].set_color('grey')
ax[2].spines['top'].set_color('grey') 
ax[2].spines['right'].set_color('grey')
ax[2].spines['left'].set_color('grey')

#fig1.set_figwidth(6)
#fig1.set_figheight(8)
plt.subplot(3,1,1)#np.mean(np.asarray(ratio).reshape(-1,wind)

#,'#EDAE49',linestyle='dashed')
ax[0].plot(exp_time_min,ratio_stima,'gray',alpha=0.6)
ax[0].plot( (all_data[0:fin:step,0]-exp_time[0])/60,ratio_facs,marker = 'v',color = 'blue',alpha=0.6)#
plt.xlim([0,fin-1])
plt.ylim([0.0,1.5])
plt.yticks(fontsize=12)
plt.xticks(fontsize=12)
#plt.grid()
plt.subplot(3,1,2)
ax[1].plot(exp_time_min,x_stima_tot1,'gray',alpha=0.6)
ax[1].plot((all_data[0:fin:step,0]-exp_time[0])/60,collins_p,marker = 'v',color ='blue',alpha=0.6)
#,'#EDAE49',linestyle='dashed')
plt.ylim([0,0.6])
plt.xlim([0,fin-1])
plt.yticks(fontsize=12)
plt.xticks(fontsize=12)
#plt.grid()
plt.subplot(3,1,3)
ax[2].plot(exp_time_min,x_stima_tot2,'gray',alpha=0.6)
ax[2].plot((all_data[0:fin:step,0]-exp_time[0])/60,lugagne_p,marker = 'v',color ='blue',alpha=0.6)
#,'#EDAE49',linestyle='dashed')
plt.xlim([0,fin-1])
plt.ylim([0,0.6])
plt.yticks(fontsize=12)
plt.xticks(fontsize=12)

fig2, ax = plt.subplots(2, 1, gridspec_kw={'height_ratios': [2,2]})
fig2.tight_layout()
fig2.set_figwidth(7)
fig2.set_figheight(5)

ax[0].spines['bottom'].set_color('grey')
ax[0].spines['top'].set_color('grey') 
ax[0].spines['right'].set_color('grey')
ax[0].spines['left'].set_color('grey')

ax[1].spines['bottom'].set_color('grey')
ax[1].spines['top'].set_color('grey') 
ax[1].spines['right'].set_color('grey')
ax[1].spines['left'].set_color('grey')




plt.subplot(2,1,1)

ax[0].plot(exp_time_min,x_stima_tot1,'gray',alpha=0.6)
ax[0].plot( (all_data[0:fin:step,0]-exp_time[0])/60,collins_p,marker = 'v',color = 'blue',alpha=0.6)#
plt.xlim([0,fin-1])
plt.ylim([0,0.6])
ax[0].tick_params(axis='both', labelsize=15)
ax[0].xaxis.set_major_locator(MaxNLocator(nbins=5))
ax[0].yaxis.set_major_locator(MaxNLocator(nbins=1))


plt.subplot(2,1,2)
ax[1].plot(exp_time_min,x_stima_tot2,'gray',alpha=0.6)
ax[1].plot((all_data[0:fin:step,0]-exp_time[0])/60,lugagne_p,marker = 'v',color ='blue',alpha=0.6)
plt.xlim([0,fin-1])
plt.ylim([0,0.6])
ax[1].tick_params(axis='both', labelsize=15)
ax[1].xaxis.set_major_locator(MaxNLocator(nbins=5))
ax[1].yaxis.set_major_locator(MaxNLocator(nbins=1))
ymin = 0.00
ymax =0.1
Pump1= Pump1/tau
fig2, ax = plt.subplots(2, 1, gridspec_kw={'height_ratios': [2,1]})
fig2.tight_layout()
fig2.set_figwidth(7)
fig2.set_figheight(5)

ax[0].spines['bottom'].set_color('grey')
ax[0].spines['top'].set_color('grey') 
ax[0].spines['right'].set_color('grey')
ax[0].spines['left'].set_color('grey')

ax[1].spines['bottom'].set_color('grey')
ax[1].spines['top'].set_color('grey') 
ax[1].spines['right'].set_color('grey')
ax[1].spines['left'].set_color('grey')
plt.subplot(2,1,1)
ax[0].plot(exp_time_min,0.6*np.ones(len(exp_time_min)),'r--',alpha=0.8)
ax[0].plot(exp_time_min,OD_measure,exp_time_min,np.add(x_stima_tot1,x_stima_tot2),'gray',alpha=0.6)
ax[0].plot(exp_time_min,OD_measure,color = 'blue',alpha=0.6)#
#plt.ylabel('D1')
plt.xlim([0,fin-1])
plt.ylim([0.0,1])
ax[0].tick_params(axis='both', labelsize=15)
ax[0].xaxis.set_major_locator(MaxNLocator(nbins=5))
ax[0].yaxis.set_major_locator(MaxNLocator(nbins=1))
#plt.grid()
plt.subplot(2,1,2)
ax[1].plot(exp_time_min,Pump1,'gray',alpha=0.6)
plt.xlim([0,fin-1])
plt.ylim([ymin,ymax])
ax[1].tick_params(axis='both', labelsize=15)
ax[1].xaxis.set_major_locator(MaxNLocator(nbins=5))
ax[1].yaxis.set_major_locator(MaxNLocator(nbins=1))
ax[1].yaxis.set_major_formatter(FormatStrFormatter('%.2f'))
plt.savefig("KFVal.pdf", format='pdf', bbox_inches='tight')
