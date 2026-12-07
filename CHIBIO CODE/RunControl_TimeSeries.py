"""
Created on Wed Jul 19 10:14:10 2023

@author: saram
"""
import tensorflow as tf
from tensorflow import keras
import paramiko
import csv
import numpy as np
import time
import os
import itertools
import matplotlib.pyplot as plt

#IMPORT MODEL
print("TimeSeries")
levels = 3


#list_action = list(np.linspace(0.0,0.02,levels))
list_action_1 = list(np.linspace(0.0,0.02,levels))
list_action_2 = list(np.linspace(0.0,0.02,2))


D =  np.asarray(list(itertools.product(list_action_1,list_action_2)))

json_file = open('Noise_6Action_/model_001.json', 'r')
loaded_model_json = json_file.read()
json_file.close()
model = keras.models.model_from_json(loaded_model_json)
# load weights into new model
#Reference_Fisso #Randomic_DQN
model.load_weights("Noise_6Action_/model.h5")
print("Loaded model from disk")



paramiko.util.log_to_file("paramiko.log")
x1 = []
x2 = []
x1_c = []
x2_c = []
r = []
rC = []
t = []
a1 = []
a2 = []

fig = plt.figure()
fig.add_subplot(311)
fig.add_subplot(312)
fig.add_subplot(313)


while (True):
    # Open a transport
    host,port = "192.168.7.2",22
    transport = paramiko.Transport((host,port))
    
    # Auth    
    username,password = "root","root"
    transport.connect(None,username,password)
    
    # Go!    
    sftp = paramiko.SFTPClient.from_transport(transport)
    
    # Download
    filepath = "/root/chibio/command_time_series.csv"
    localpath = "C:/Users/saram/OneDrive/Desktop/EnvChiBio/command_time_series.csv"
    sftp.get(filepath,localpath)
    
    
    
    data = []
    
    with open('command_time_series.csv', newline='') as csvfile:
        spamreader = csv.reader(csvfile, delimiter=',')
        for row in spamreader:
            for elem in row:
                data.append(elem)  
    rd = float(data[11])
    ODd = float(data[12])
    x1d = ODd/(rd+1)
    x2d =  rd*ODd/(rd+1)
    state = []
    
    for i in range(1,6):
        state.append(float(data[i])-x1d)
    for i in range(6,11):
        state.append(float(data[i])-x2d)                 

    flag = int(data[15])
    
    
    if flag == 1 :
        
        os.system('cls' if os.name == 'nt' else 'clear')
        print("Waiting for new measure")        
        
    else:
        
        print("Computing Control Action. measured state:", [float(data[5]),float(data[10])])
        #state = np.array([measure,target])
        state_tensor = tf.convert_to_tensor(state)
        state_tensor = tf.expand_dims(state_tensor, 0)
        action_probs = model(state_tensor, training=False)
        action = tf.argmax(action_probs[0]).numpy()

        control1 = D[action,0]
        control2 = D[action,1]
        data[13] = control1
        data[14] = control2
        data[15] =1
        with open('command_time_series.csv', 'w' ,newline='') as csvfile:
            spamwriter = csv.writer(csvfile, delimiter=',')
            spamwriter.writerow(data)
        sftp.put(localpath,filepath)
       
        x1.append(float(data[5]))
        x2.append(float(data[10]))
        ref =float(data[11])
        r.append(float(x2[-1])/float(x1[-1]))

        if not t:
            t.append(0)
        else:    
            t.append(t[-1]+1)
        a1.append(control1)
        a2.append(control2)
        
        np.save('x1_tot',x1)
        np.save('x2_tot',x2)
        np.save('ratio_tot',r)
        np.save('control1',a1)
        np.save('control2',a2)
        
        plt.subplot(311)
        plt.plot(t,x1)
        plt.xlabel('t',fontsize=13)
        plt.ylabel('x1',fontsize=13)
        plt.subplot(312)
        plt.plot(t,x2)
        plt.xlabel('t',fontsize=13)
        plt.ylabel('x2',fontsize=13)
        plt.subplot(313)
        plt.plot(t,r,t,ref*np.ones(len(r)))
        plt.xlabel('t',fontsize=13)
        plt.ylabel('ratio',fontsize=13)
        plt.draw 
        plt.pause(0.001)

    # Close
    if sftp: sftp.close()
    if transport: transport.close()
    time.sleep(0.1)  
    # Close
    if sftp: sftp.close()
    if transport: transport.close()
    time.sleep(0.1)     

