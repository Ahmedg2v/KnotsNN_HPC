import numpy as np
import random
from knotgridrand.misc import add_pts, rotate

def select_knot(arr,idx,target_size,rng,mode='xyz_rotate'):
    if mode=='xyz_rotate':
        m_knot = add_pts(rotate(arr[idx],rng),target_size).flatten()
    elif mode=='xyz':
        m_knot = add_pts(arr[idx],target_size).flatten()
    elif mode=='sta_writhe':
        m_knot = arr[idx].flatten()
    
    return m_knot

def batch_gen_3(arr0,arr1,arr2,batch_size,target_size,rng,mode='xyz_rotate'):
    data=[]
    labels=[]

    for m in range(batch_size):
        ch=random.choice([0,1,2])

        if ch==0:
            idx = random.choice(range(len(arr0)))
            data.append(select_knot(arr0,idx,target_size,rng,mode))
            labels.append([1,0,0])
        
        if ch==1:
            idx = random.choice(range(len(arr1)))
            data.append(select_knot(arr1,idx,target_size,rng,mode))
            labels.append([0,1,0])
        
        if ch==2:
            idx = random.choice(range(len(arr2)))
            data.append(select_knot(arr2,idx,target_size,rng,mode))
            labels.append([0,0,1])

    data=np.array(data, dtype=np.float64)
    labels=np.array(labels, dtype=np.float64)
    
    return data,labels
            
def batch_gen_2(arr0,arr1,batch_size,target_size,rng,mode='xyz_rotate'):
    data=[]
    labels=[]
    
    for m in range(batch_size):
        ch=random.choice([0,1])

        if ch==0:
            idx = random.choice(range(len(arr0)))
            data.append(select_knot(arr0,idx,target_size,rng,mode))
            labels.append([1,0])
        
        if ch==1:
            idx = random.choice(range(len(arr1)))
            data.append(select_knot(arr1,idx,target_size,rng,mode))
            labels.append([0,1])
    
    data=np.array(data, dtype=np.float64)
    labels=np.array(labels, dtype=np.float64)

    return data,labels

def Batch_shuffle(data,labels,rng):
    p=rng.permutation(len(data))
    data=data[p]
    labels=labels[p]

    return data,labels
