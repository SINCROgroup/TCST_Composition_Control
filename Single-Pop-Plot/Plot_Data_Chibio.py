#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Created on Wed Jul 26 16:28:24 2023

@author: sarabrancato
"""


import numpy as np

import matplotlib
import matplotlib.pyplot as plt
import math

def Eval_ISE_ITAE(x_tot,t_tot,ref,dt):
    ISE = []
    ITAE = []
    dt = t_tot[-1]/len(t_tot)
    for i in range(len(x_tot)):
        err =(x_tot[i]-ref)**2
        #print(error1_1 )
        ITAE.append(i*(abs(math.sqrt(err))))
        ISE.append(err)
    ise = np.trapz(ISE,t_tot,dt)
    itae = np.trapz(ITAE,t_tot,dt) 
    return ise,itae  

def Eval_ta_err_max(x_tot,t_tot,ref,L):
    
    mean_end = np.mean(x_tot[-10:-1])
    eps_up = mean_end + mean_end*0.05
    eps_down = mean_end - mean_end*0.05  
    save_i = 0
    count = 0  
    for i in range(len(x_tot)):
        if(x_tot[i]<eps_up and x_tot[i]>eps_down):
            save_i = i
            count +=1
        else: 
            count = 0    
        if count > L:
            break;    
    
    if count >L: 
        save_i = save_i - L
    else: 
        save_i = len(x_tot)-1
        
    t_s = t_tot[save_i]
    error_max = np.max(abs(ref*np.ones(len(x_tot)-save_i) - np.asarray(x_tot[save_i:len(x_tot)])))/ref    
    return t_s,error_max  

csfont = {'fontname':'Palatino'}




plt.show()
str1= "MPC" #"PI"#"MPC"#
ref = 0.5
str2 = "Temp_" #"MPC"#"05_""05_"# "05_"#
str3 = "_OD.npy"
str4 ="_P1.npy"
str6 ="_Temp.npy"
is_av = []
it_av=[]
ts_av=[]
e_av = []
x_list = []
u_list = []
t_list = []
c_av = []
if str2 == "Temp_":#"08_":#
    t_end=60#"Temp_":#
    iniz= 0
else: 
    t_end = 28   
    iniz= 2
t = np.linspace(0,t_end,t_end)    
iniz =0
controlEffort=0
for i in range(3):
    print(i)
    #DATI-PY-Chi.Bio #Temperature
    str5 ="Temperature/"+str1+"_"+str2+str(i+1)+str3
    print('load',str5)
    x_list.append(np.load(str5))
    str5 ="Temperature/"+str1+"_"+str2+str(i+1)+str4
    print('load',str5)
    u_list.append(np.load(str5))
    str5 ="Temperature/"+str1+"_"+str2+str(i+1)+str6
    #print('load',str5)
    t_list.append(np.load(str5))
   # ts, err_m = Eval_ta_err_max(x_list[i][iniz:],t[iniz:], ref, 3) 
   # ts_av.append(ts)
   # e_av.append(err_m)
    dt = 1
    t_end =59
    #iniz = 29
    if i == 1:
          x_list[1]=np.append(x_list[1],x_list[1][-1])  
          u_list[1]=np.append(u_list[1],u_list[1][-1])  
          t_list[1]=np.append(t_list[1],t_list[1][-1])  
    for e in range(len(u_list[i])-1):
        controlEffort+= abs(u_list[i][e+1]-u_list[i][e])/0.02
        
    ise,itae = Eval_ISE_ITAE(x_list[i][iniz:t_end],t[iniz:t_end], ref,dt)
    is_av.append(ise)
    it_av.append(itae)
    c_av.append(controlEffort/len(u_list[i]))
  

temp_set=np.load("Temperature/Temp_set.npy")

print(str1," ",str2) 
print("ISE")  
print(np.mean(is_av))  
print(np.std(is_av))  
print("ITAE")  
print(np.mean(it_av))  
print(np.std(it_av))  
print("control Effort")
print(np.mean(c_av))
print(np.std(c_av))
#print(np.mean(ts_av))  
#print("err")  
#print(np.mean(e_av))  
tot_x=np.array([x_list[1],x_list[0],x_list[2]])
mean_OD = np.mean(tot_x,axis=0)

std_OD = np.std(tot_x,axis=0)   
tot_u = np.array([u_list[1],u_list[0],u_list[2]])
mean_P1 = np.mean(tot_u,axis=0)
std_P1 = np.std(tot_u,axis=0)    

tot_temp = np.array([t_list[1],t_list[0],t_list[2]])
mean_temp = np.mean(tot_temp,axis=0)
std_temp = np.std(tot_temp,axis=0)    
    
a=1
plt.figure(a)
# plot results
plt.subplot(3,1,1)
plt.plot(t,mean_OD,t,ref*np.ones(len(t)))#x_data)
plt.fill_between(t, mean_OD - std_OD, mean_OD + std_OD, alpha=0.2)
plt.xlim([0, t_end])
plt.ylim([0.4,1])

plt.xticks(**csfont, fontsize=13)
plt.ylabel('OD',**csfont, fontsize=14)
plt.yticks(**csfont, fontsize=13)

plt.grid()
#plt.legend(["OD","Set point"])
#plt.title(str1)  
plt.subplot(3,1,2)
plt.plot(t,mean_P1)
plt.fill_between(t, mean_P1- std_P1, mean_P1 + std_P1, alpha=0.2)
plt.xlim([0, t_end])
plt.ylim([0,0.021])
plt.xlabel('Time [min]',**csfont, fontsize=14)
plt.xticks(**csfont, fontsize=13)
plt.ylabel('u',**csfont, fontsize=14)
plt.yticks(**csfont, fontsize=13)
plt.grid()
plt.subplot(3,1,3)
plt.plot(t,temp_set, t, mean_temp)
plt.fill_between(t, mean_temp- std_temp, mean_temp + std_temp, alpha=0.2)
plt.xlabel('Time [min]',**csfont, fontsize=14)
plt.xticks(**csfont, fontsize=13)
plt.ylabel('Temp',**csfont, fontsize=14)
plt.yticks(**csfont, fontsize=13)
plt.xlim([0, t_end])
plt.ylim([29,39])
plt.grid()
mngr = plt.get_current_fig_manager()
# to put it into the upper left corner for example:
mngr.window.setGeometry(50,100,640, 640)    


a=a+1
plt.figure(a)
# plot results
plt.subplot(3,1,1)

plt.plot(t,ref*np.ones(len(t)),'r--',alpha=0.8)#x_data)t,x_list[0],t,x_list[1],t,x_list[2],t,

plt.plot(t,x_list[0],'k-v',alpha=0.4)
plt.plot(t,x_list[1],'k-h',alpha=0.4)
plt.plot(t,x_list[2],'k-*',alpha=0.4)
plt.plot(t,mean_OD,color = 'blue',alpha=0.8,linewidth =2)#x_data)
#plt.fill_between(t, mean_OD - std_OD, mean_OD + std_OD, color = 'blue',alpha=0.2)

plt.xticks(**csfont, fontsize=13)
plt.ylabel('OD',**csfont, fontsize=14)
plt.yticks(**csfont, fontsize=13)

#plt.xlabel('time')
plt.xlim([-0.1, t_end])
plt.ylim([0.2,1])
plt.grid()
#plt.legend(["OD","Set point"])
#plt.ylabel('OD')
#plt.title(str1)  
plt.subplot(3,1,2)
centers = t[:-1]#t[:-1]+ np.diff(t) / 2
plt.step(t,u_list[0],color = 'black',alpha=0.4)
plt.plot(centers, u_list[0][:-1],'kv',alpha=0.4)#,'k-v',alpha=0.4)
plt.step(t,u_list[1],color = 'black',alpha=0.4)
plt.plot(centers,u_list[1][:-1],'kh',alpha=0.4)
plt.step(t,u_list[2],color = 'black',alpha=0.4)#,'k-*',alpha=0.4)
plt.plot(centers,u_list[2][:-1],'k*',alpha=0.4)
plt.step(t,mean_P1,color='blue',alpha=0.8,linewidth =2)

#plt.plot(centers, mean_P1[:-1],'b^',alpha=0.4)
#plt.ylabel('Pump1')
plt.xlim([-0.1, t_end])
plt.ylim([-0.0005,0.021])
# plt.subplot(3,1,3)
# plt.plot(t,temp_set, t, t_list[0])
# plt.xlabel('time')
# plt.ylabel('Temp')
# plt.xlim([0, t_end])
# plt.ylim([29,39])
# plt.grid()
plt.xlabel('Time [min]',**csfont, fontsize=14)
plt.xticks(**csfont, fontsize=13)
plt.ylabel('u',**csfont, fontsize=14)
plt.yticks(**csfont, fontsize=13)
plt.grid()
plt.subplot(3,1,3)
plt.plot(t,temp_set,'r--',alpha=0.8)#x_data)t,x_list[0],t,x_list[1],t,x_list[2],t,
plt.plot(t,t_list[0],'k-v',alpha=0.4)
plt.plot(t,t_list[1],'k-h',alpha=0.4)
plt.plot(t,t_list[2],'k-*',alpha=0.4)
plt.plot(t,mean_temp,color = 'blue',alpha=0.8,linewidth =2)#x_data)

plt.xlabel('Time [min]',**csfont, fontsize=14)
plt.xticks(**csfont, fontsize=13)
plt.ylabel('Temp',**csfont, fontsize=14)
plt.yticks(**csfont, fontsize=13)
plt.xlim([0, t_end])
plt.ylim([29,39])
plt.grid()
mngr = plt.get_current_fig_manager()
# # to put it into the upper left corner for example:
mngr.window.setGeometry(50,100,640, 640)  

# a=a+1
# plt.figure(a)
# # plot results
# plt.subplot(2,1,1)
# plt.plot(t,x_list[1],t,ref*np.ones(len(t)))#x_data)
# plt.xlabel('time')
# plt.xlim([0, t_end])
# plt.ylim([0.2,1])
# plt.grid()
# #plt.legend(["OD","Set point"])
# plt.ylabel('OD')
# plt.title(str1)  
# plt.subplot(2,1,2)
# plt.plot(t,u_list[1])
# plt.xlabel('time')
# plt.ylabel('Pump1')
# plt.xlim([0, t_end])
# plt.ylim([0,0.021])
# plt.grid()
# # plt.subplot(3,1,3)
# # plt.plot(t,temp_set, t, t_list[1])
# # plt.xlabel('time')
# # plt.ylabel('Temp')
# # plt.xlim([0, t_end])
# # plt.ylim([29,39])
# # plt.grid()
# mngr = plt.get_current_fig_manager()
# # to put it into the upper left corner for example:
# mngr.window.setGeometry(50,100,640, 640) 
# a=a+1
# plt.figure(a)
# # plot results
# plt.subplot(2,1,1)
# plt.plot(t,x_list[2],t,ref*np.ones(len(t)))#x_data)
# plt.xlabel('time')
# plt.xlim([0, t_end])
# plt.ylim([0.2,1])
# plt.grid()
# plt.legend(["OD","Set point"])
# plt.ylabel('OD')
# plt.title(str1)  
# plt.subplot(2,1,2)
# plt.plot(t,u_list[2])
# plt.xlabel('time')
# plt.ylabel('Pump1')
# plt.xlim([0, t_end])
# plt.ylim([0,0.021])
# plt.grid()
# # plt.subplot(3,1,3)
# # plt.plot(t,temp_set, t, t_list[2])
# # plt.xlabel('time')
# # plt.ylabel('Temp')
# # plt.xlim([0, t_end])
# # plt.ylim([29,39])
# # plt.grid()
# mngr = plt.get_current_fig_manager()
# # to put it into the upper left corner for example:
# mngr.window.setGeometry(50,100,640, 640)    