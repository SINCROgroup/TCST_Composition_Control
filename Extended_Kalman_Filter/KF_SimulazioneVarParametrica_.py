#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Created on Sun Feb  1 14:33:39 2026

@author: sarabrancato
"""


import numpy as np
import math
import random
import matplotlib.pyplot as plt
import pandas as pd
from pathlib import Path

# ===================== METRICHE =====================

def Eval_ISE_ITAE(x_tot,t,ref,dt):
    ISE = []
    ITAE = []
    for i in range(len(x_tot)):
        err =(x_tot[i]-ref)**2
        ITAE.append(i*(abs(math.sqrt(err))))
        ISE.append(err)
    ise = np.trapz(ISE,t,dt)
    itae = np.trapz(ITAE,t,dt) 
    return ise,itae 

# ===================== MODELLI =====================

def ChiBio2(x,value,parameter,dt=1):
    mu1 =parameter[0]
    mu2= parameter[1]
    x_20 =parameter[2]
    value1= value[0]
    value2= value[1]

    x1_dot = mu1*x[0] - (value1+value2)*x[0];
    x2_dot = mu2*x[1] - value1*x[1] -value2*(x[1]-x_20);

    x1_new = x[0] +  x1_dot*dt
    x2_new = x[1] +  x2_dot*dt

    if x1_new<0: x1_new =0
    if x2_new<0: x2_new =0

    return [x1_new, x2_new]

def Bang_SC(x1,x2,rd,ODd):
    x1d = ODd/(1+rd)
    x2d = rd*ODd/(1+rd)

    if (x1<x1d and x2<=x2d):
        D1,D2 = 0,0
    elif (x1>=x1d and x2<=x2d):  
        D1,D2 = 0,0.02
    elif (x1>x1d and x2>x2d):
        D1,D2 = 0.02,0.0
    else:   
        D1,D2 = 0.0,0.0
    return (D1,D2)

# ===================== SIMULAZIONE =====================

def run_simulation(mu1_sim, mu2_sim, mu1_kf, mu2_kf,con,p1,p2):

    # ---- PARAMETRI ----
    x0 = [0.4,0.2]
    x_20 = 0.70
    tau = 0.2149
    ref = 1
    ref_D1=0.7
    N = 250
    dt = 1

    parameter = np.array([mu1_sim,mu2_sim,x_20])

    A = np.array([[mu1_kf, 0], [0, mu2_kf]])
    B0 = np.array([[0, 0], [0, x_20]])
    H = np.array([[1,1]])
    Q = np.eye(2)*1e-5
    R = np.eye(1)*5.12
    P = np.eye(2)*0.07

    x0_stima = [0.5,0.3]

    x_tot1=[x0[0]]; x_tot2=[x0[1]]
    x_stima_tot1=[x0_stima[0]*(1+0.1)]; x_stima_tot2=[x0_stima[1]*(1+0.1)]
    ratio=[x0[1]/x0[0]]

    for i in range(int(N/dt)):

        D1,D2 = Bang_SC(x0_stima[0],x0_stima[1],ref,ref_D1)
        value = [D1/tau,D2/tau]

        F = np.array([[mu1_kf -(value[0]+value[1]), 0],
                      [0, mu2_kf-(value[0]+value[1])]])

        # ---- PREDICT ----
        x_dot = np.dot(A,x0_stima) + np.dot(-1*np.array([[x0_stima[0], x0_stima[0]],
                                                         [x0_stima[1],x0_stima[1]]]),value) + np.dot(B0,value)
        x_stima = x0_stima + x_dot*dt

        P_dot = np.dot(F, P)+ np.dot(P,F.T) + Q
        P = P + P_dot*dt

        x_stima_tot1.append(x_stima[0])
        x_stima_tot2.append(x_stima[1])

        # ---- PROCESSO REALE ----
        #value_diff = [max(value[0]+random.uniform(-0.01,0.01),0),
        #              max(value[1]+random.uniform(-0.01,0.01),0)]

        x = ChiBio2(x0,value,parameter,dt)
        measure = x[0] +x[1]

        x_tot1.append(x[0]); x_tot2.append(x[1])
        ratio.append(x[1]/x[0])
        x0 = x

        # ---- UPDATE ----
        y = measure - np.dot(H, x_stima)
        S = R + np.dot(np.dot(H,P),H.T)
        K =np.dot(np.dot(P, H.T),  np.linalg.inv(S))

        x_stima = x_stima + np.dot(K, y)
        x_stima = np.maximum(x_stima,0)

        x0_stima = x_stima    
        P = np.dot(np.eye(2) - np.dot(K, H), P)

    t = np.linspace(0, N,1+int(N/dt))
    err1 = np.square(np.subtract(np.asarray(x_tot1),np.asarray(x_stima_tot1))).mean() 
    err2 = np.square(np.subtract(np.asarray(x_tot2),np.asarray(x_stima_tot2))).mean()
    err_tot = (err1+err2)*0.5
    ise,itae = Eval_ISE_ITAE(ratio,t,ref,dt)
    if con:
        t = np.linspace(0, N, 1 + int(N/dt))

        # Figura più larga: spazio dedicato alle legende sulla destra.
        fig, axes = plt.subplots(3, 1, figsize=(15, 10), sharex=True)

        # ---- RATIO ----
        axes[0].plot(t, ratio, label="ratio", color="blue",linewidth =2.0)
        axes[0].plot(
            t,
            np.array(x_stima_tot2) / np.array(x_stima_tot1),
            label="ratio EKF",
            color="gray",linewidth =2.0
        )
        axes[0].plot(t, np.ones(len(t)), "--", label="ref",linewidth =2.0)
        axes[0].set_ylabel("ratio", fontsize=20)
        axes[0].set_ylim([0.4, 1.8])
        axes[0].tick_params(axis="both", labelsize=20)
        axes[0].grid()
        axes[0].legend(
            loc="center left",
            bbox_to_anchor=(1.02, 0.5),
            fontsize=20,
            framealpha=0.95,
            borderaxespad=0
        )

        # ---- OD ----
        axes[1].plot(t, np.array(x_tot1) + np.array(x_tot2),
                     label="OD", color="blue",linewidth =2.0)
        axes[1].plot(t, np.array(x_stima_tot1) + np.array(x_stima_tot2),
                     label="OD EKF", color="gray",linewidth =2.0)
        axes[1].plot(t, 0.7 * np.ones(len(t)), "--", label="ref",linewidth =2.0)
        axes[1].set_ylabel("OD", fontsize=20)
        axes[1].set_ylim([0.55, 1.0])
        axes[1].tick_params(axis="both", labelsize=20)
        axes[1].grid()
        axes[1].legend(
            loc="center left",
            bbox_to_anchor=(1.02, 0.5),
            fontsize=20,
            framealpha=0.95,
            borderaxespad=0
        )

        # ---- X1, X2 ----
        axes[2].plot(t, x_tot1, color="blue", label="x1",linewidth =2.0)
        axes[2].plot(t, x_tot2, color="royalblue", linestyle="--", label="x2",linewidth =2.0)
        axes[2].plot(t, x_stima_tot1, color="gray", label="x1 EKF",linewidth =2.0)
        axes[2].plot(t, x_stima_tot2, color="dimgray",
                     linestyle="--", label="x2 EKF",linewidth =2.0)
        axes[2].set_ylabel("x1, x2", fontsize=20)
        axes[2].set_xlabel("time", fontsize=20)
        axes[2].set_ylim([0.1, 0.5])
        axes[2].tick_params(axis="both", labelsize=20)
        axes[2].grid()
        axes[2].legend(
            loc="center left",
            bbox_to_anchor=(1.02, 0.5),
            fontsize=20,
            framealpha=0.95,
            borderaxespad=0
        )

        # Lascia libera la colonna destra per le legende.
        fig.subplots_adjust(left=0.12, right=0.76, top=0.97,
                            bottom=0.09, hspace=0.28)

        # Salva i PDF nella sottocartella "grafici" accanto allo script.
        output_dir = Path(__file__).resolve().parent / "grafici"
        output_dir.mkdir(parents=True, exist_ok=True)
        output_file = output_dir / f"{p1:.2f}{p2:.1f}.pdf"

        fig.savefig(output_file, format="pdf", bbox_inches="tight")
        print(f"Grafico salvato in: {output_file}")

        plt.show()
        plt.close(fig)

    return err1,err2,err_tot,ise,itae

# ===================== SENSITIVITY =====================

mu1_nom = 0.0213
mu2_nom = 0.0110
perc = np.array([0.00, 0.1, 0.30])

N_RUNS = 50

results = []

# Genera esattamente i tre casi richiesti: 0%, 10% e 30%
for p1 in perc:
    if p1== 0.1:
        p2= 0.05
    else:
        p2= p1    
    

    err1_list, err2_list, err_tot_list, ise_list, itae_list = [], [], [], [], []

    for k in range(N_RUNS):
        mu1_sim = np.random.uniform(mu1_nom*(1-p1),mu1_nom*(1+p1))
        mu2_sim = np.random.uniform(mu2_nom*(1-p2),mu2_nom*(1+p2))

        con = (k == 0)
        err1,err2,err_tot,ise,itae = run_simulation(
            mu1_sim, mu2_sim, mu1_nom, mu2_nom, con, p1, p2
        )
        err1_list.append(err1)
        err2_list.append(err2)
        err_tot_list.append(err_tot)
        ise_list.append(ise)
        itae_list.append(itae)

    # ---- MEDIE ----
    results.append([
        p1, p2,
        mu1_sim, mu2_sim,
        np.mean(err1_list),
        np.mean(err2_list),
        np.mean(err_tot_list),
        np.mean(ise_list),
        np.mean(itae_list)
    ])


df = pd.DataFrame(results, columns=[
    "Δmu1","Δmu2","mu1_sim","mu2_sim",
    "MSE_x1_mean","MSE_x2_mean","Mean_err",
    "ISE_ratio_mean","ITAE_ratio_mean"
])

df.to_csv("sensitivity_mu1_mu2_mean50_new.csv",index=False)
print(df)
