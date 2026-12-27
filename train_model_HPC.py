import numpy as np
import random
import sys
from NN_modules.layers import Dense
from NN_modules.activations import ReLU, Softmax
from NN_modules.activations import Tanh
from NN_modules.optimizers import SGD, Adam
from NN_modules.train_test import Train_2, Train_3

#wr_3_1=np.load('outputs/100k_40k_1200_6,2,0,1,1_m4__3_1_wr_100_2200.npz',allow_pickle=True)['sta']
#wr_4_1=np.load('outputs/100k_40k_1200_6,2,0,1,1_m4__4_1_wr_100_2200.npz',allow_pickle=True)['sta']
#wr_0=np.load('outputs/100k_40k_1200_6,2,0,1,1_m4__unknot_wr_100_2200.npz',allow_pickle=True)['sta']
#lookup_table = {0: wr_0, 3_1: wr_3_1, 4_1: wr_4_1}


arr_0=np.load('outputs/100k_40k_1200_6,2,0,1,1_m4__unknot_xyz.npz',allow_pickle=True)['xyz']
arr_3_1=np.load('outputs/100k_40k_1200_6,2,0,1,1_m4__3_1_xyz.npz',allow_pickle=True)['xyz']
arr_4_1=np.load('outputs/100k_40k_1200_6,2,0,1,1_m4__4_1_xyz.npz',allow_pickle=True)['xyz']

lookup_table = {0: arr_0, 3_1: arr_3_1, 4_1: arr_4_1}

task_id = int(sys.argv[1])
seed = 123456 + task_id * 1000
rng = np.random.default_rng(seed)

batch_size=128
epochs=50
learning_rate=0.005
optimizer = SGD(learning_rate)
#optimizer = Adam(0.001,0.9,0.999,1e-8)

model_2=[Dense(6600,1024),
         ReLU(),
         Dense(1024,2),
         Softmax()]

model_3=[Dense(6600,1024),
         ReLU(),
         Dense(1024,3),
         Softmax()]
         
#       Dense(128,32),
#       ReLU(),       
#         Dense(256,256),
#         ReLU(),


def main(task_id):
    if task_id==0:
        Train_2(0, 3_1, lookup_table, model_2, task_id, batch_size, epochs, optimizer, target_size=2200, mode='xyz_rotate')
    
    if task_id==1:
        Train_2(0, 4_1, lookup_table, model_2, task_id, batch_size, epochs, optimizer, target_size=2200, mode='xyz_rotate')
        
    if task_id==2:
        Train_2(3_1, 4_1, lookup_table, model_2, task_id, batch_size, epochs, optimizer, target_size=2200, mode='xyz_rotate')
        
    if task_id==3:
        Train_3(0, 3_1, 4_1, lookup_table, model_3, task_id, batch_size, epochs, optimizer, target_size=2200, mode='xyz_rotate')

if __name__ == "__main__":
    task_id = int(sys.argv[1])
    main(task_id)
