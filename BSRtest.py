import numpy as np
import numpy
import torch
import torch.nn as nn
import csv
import math
import cmath
import numpy as np
import matplotlib.pyplot as plt
from torch import autograd
from torch.autograd import Variable
from scipy.fftpack import fft, ifft
from scipy.signal import savgol_filter
def simple_moving_average(data, window_size):
    window = np.ones(window_size) / window_size
    return np.convolve(data, window, mode='same')
def get_dynamic_weights(step,iterations,alpha_start=0.5,alpha_end=0.1):
    alpha=alpha_start+(alpha_end-alpha_start)*(step/iterations)
    beta=1-alpha
    return alpha,beta
def max_normalize_matrix_global(matrix):
    matrix_min=np.min(matrix)
    matrix_max=np.max(matrix)
    return (matrix-matrix_min)/(matrix_max-matrix_min)
VS=np.genfromtxt("./VS30.csv", delimiter=",")
VS=np.array(VS)/100
VS=VS.reshape(-1,1)
VS=VS.reshape(VS.shape[0],VS.shape[1],1)
VS_ZL0=torch.from_numpy(VS).float()
B30=np.genfromtxt("./B30.csv", delimiter=",")
B30=np.array(B30)
B30=B30.reshape(-1,1)
B30=B30.reshape(B30.shape[0],B30.shape[1],1)
B30_ZL0=torch.from_numpy(B30).float()
EWX = np.genfromtxt("./EWX.csv", delimiter=",")
EWX = np.array(EWX)/100
EWX1T=EWX.T
EWX = EWX.reshape(EWX.shape[0],EWX.shape[1],1)
EWX_ZL = torch.from_numpy(EWX).float()
NSX = np.genfromtxt("./NSX.csv", delimiter=",")
NSX = np.array(NSX)/100
NSX1T=NSX.T
NSX = NSX.reshape(NSX.shape[0],NSX.shape[1],1)
NSX_ZL = torch.from_numpy(NSX).float()

VS_ZL=VS_ZL0+EWX_ZL/10000
B30_ZL=B30_ZL0+EWX_ZL/10000
shuru_ZL=torch.cat((EWX_ZL,NSX_ZL, VS_ZL,B30_ZL),2)
print(shuru_ZL.shape)
EWS=np.genfromtxt("EWS.csv", delimiter=",")
EWS=EWS.reshape(EWS.shape[0],EWS.shape[1],1)/100
EWS_ZL=torch.from_numpy(EWS).float()
NSS=np.genfromtxt("NSS.csv", delimiter=",")
NSS=NSS.reshape(NSS.shape[0],NSS.shape[1],1)/100
NSS_ZL=torch.from_numpy(NSS).float()
shuchu_ZL=torch.cat((EWS_ZL,NSS_ZL),2)
print(shuchu_ZL.shape)
BSRM=np.genfromtxt("BSRMZ.csv", delimiter=",")
BSRM=np.array(BSRM).T
RSR=np.genfromtxt("RSRZ.csv", delimiter=",")
RSR=np.array(RSR).T
RSRGY=max_normalize_matrix_global(RSR)
RSRNL_ZL=torch.from_numpy(RSRGY).float()
NN=shuru_ZL.shape[1]
NN1=shuru_ZL.shape[0]
NN2=int(NN/2)
fEWS=np.zeros((NN,NN1),dtype=complex)
fNSS=np.zeros((NN,NN1),dtype=complex)
fEWX=np.zeros((NN,NN1),dtype=complex)
fNSX=np.zeros((NN,NN1),dtype=complex)

fEWS2=np.zeros((NN2,NN1),dtype=float)
fNSS2=np.zeros((NN2,NN1),dtype=float)
fEWX2=np.zeros((NN2,NN1),dtype=float)
fNSX2=np.zeros((NN2,NN1),dtype=float)

flyEWS=np.zeros((NN2,NN1),dtype=float)
flyNSS=np.zeros((NN2,NN1),dtype=float)
flyEWX=np.zeros((NN2,NN1),dtype=float)
flyNSX=np.zeros((NN2,NN1),dtype=float)

window_size=20
window_size2=3
poly_order=1
training_loss,loss_D,loss_P=[],[],[]

class LSTM_NET(nn.Module):
    def __init__(self, input_size, hidden_size,output_size,dropout_p=0.5):
        super(LSTM_NET, self).__init__()
        self.lstm = nn.LSTM(input_size, hidden_size, batch_first=True)
        self.lstm = nn.LSTM(input_size, hidden_size, batch_first=True)
        self.dropout = nn.Dropout(p=dropout_p)
        self.linear = nn.Linear(hidden_size,output_size)

    def forward(self, x):
        lstm_out, _ = self.lstm(x)  
        linear_out = self.linear(lstm_out[:,:,:])
        out_final = linear_out
        return out_final

net = LSTM_NET(shuru_ZL.shape[2],40,shuchu_ZL.shape[2])
mse_cost_function = nn.MSELoss(reduction='mean')  
optimizer = torch.optim.Adam(net.parameters(), lr=1e-4)  # 优化器
iterations = 1000
for epoch in range(iterations):
    optimizer.zero_grad() 
    y_pred=net(shuru_ZL)
    y_pred0=y_pred.detach().numpy()
    EWS=y_pred0[:, :, 0].T
    NSS=y_pred0[:, :, 1].T
    for i in range(NN1):
        fs=100;
        EWS0=EWS[:,i]
        NSS0=NSS[:,i]
        fEWS[:,i]=fft(EWS0)
        fNSS[:,i]=fft(NSS0)
        fEWS1=2*abs(fEWS)/NN
        fNSS1=2*abs(fNSS)/NN
        fEWS2[:,i]=fEWS1[range(int(NN/2)),i]
        fNSS2[:,i]=fNSS1[range(int(NN/2)),i]
        flyEWS[:,i]=simple_moving_average(fEWS2[:, i],window_size)
        flyNSS[:,i]=simple_moving_average(fNSS2[:, i],window_size)
        EWX0=EWX1T[:,i]
        NSX0=NSX1T[:,i]
        fEWX[:,i]=fft(EWX0)
        fNSX[:,i]=fft(NSX0)
        fEWX1=2*abs(fEWX)/NN
        fNSX1=2*abs(fNSX)/NN
        fEWX2[:,i]=fEWX1[range(int(NN/2)),i]
        fNSX2[:,i]=fNSX1[range(int(NN/2)),i]
        flyEWX[:,i]=simple_moving_average(fEWX2[:, i],window_size)
        flyNSX[:,i]=simple_moving_average(fNSX2[:, i],window_size)
    fend=50
    xf=np.array(np.arange(NN))
    xf2=xf[range(int(NN/2))]/50
    Fac=fend/xf2[-1]
    xf2=Fac*xf[range(int(NN/2))]/50
    xf2[0]=xf2[1]
    F=20
    ff0=xf2[1]
    NF=int(math.ceil(F/ff0))
    flyEWS2=flyEWS[0:NF]
    flyNSS2=flyNSS[0:NF]
    flyEWX2=flyEWX[0:NF]
    flyNSX2=flyNSX[0:NF]
    BSR0=numpy.sqrt(((flyEWS2)**2+(flyNSS2)**2)/((flyEWX2)**2+(flyNSX2)**2))
    BSR=np.zeros((NF,NN1),dtype=float)
    window_size=1
    window_size2=19
    poly_order=1
    for i in range(NN1):
        BSR[:,i]=simple_moving_average(BSR0[:,i],window_size)
        BSR[:,i]=savgol_filter(BSR[:,i],window_size2,poly_order)
    BSR=np.array(BSR)
    BSR2=BSR[::2,:]
    RSRNLY=BSR2/BSRM
    RSRNLY=max_normalize_matrix_global(RSRNLY)
    RSRNLY_ZL=torch.from_numpy(RSRNLY).float()
    loss_phy=mse_cost_function(RSRNL_ZL,RSRNLY_ZL)
    loss_data = mse_cost_function(y_pred,shuchu_ZL)
    weight1, weight2 = get_dynamic_weights(epoch, iterations)
    loss=loss_data+loss_phy
    loss.backward()
    optimizer.step()
    training_loss.append(loss.item())
    if loss<0.006:
        break
    if (epoch + 1) % 20 == 0:
        print(f'Epoch [{epoch+1}/{iterations}], Loss: {loss.item():.4f}')
epoch=[]
for i in range(iterations):
        epoch.append(i)
np.savetxt('epoch.txt',epoch)
plt.show()
print("End")



