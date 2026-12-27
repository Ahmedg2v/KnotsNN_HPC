import numpy as np
import sys

knot_id = sys.argv[1]       # knot_id is a string that specifies the knot type, e.g. unknot, 3_1 or 4_1.
mode = sys.argv[2]          # mode is a string that specifies the type of data to be loaded and processed, xyz or writhe.

# GENERAL USE SINGLEE TYPE
if knot_id!='034':
    ## XYZ COORDINATES
    if mode == 'xyz':
        knots = np.load(f'outputs/100_40k_1200_6,2,0,1,1_m4__{knot_id}/task{knot_id}.npz',allow_pickle=True)['xyz']
        array = []
        
        for k in range(len(knots)):
            array.append(knots[k])
        
        np.savez_compressed(f'outputs/100k_40k_1200_6,2,0,1,1_m4__{knot_id}_xyz.npz',xyz=np.array(array, dtype='object'))

    ## STA WRITHE
    if mode == 'writhe':
        sta = []

        for k in range(1000):
            wr=np.load(f'outputs/100_40k_1200_6,2,0,1,1_m4__{knot_id}_wr/writhe{k}.npz',allow_pickle=True)['writhes']
            for m in range(len(wr)):
                sta.append(wr[m])

        np.savez_compressed(f'outputs/100k_40k_1200_6,2,0,1,1_m4__{knot_id}_wr_100_2200.npz',sta=np.array(sta))

# UNKNOT, 3_1 AND 4_1
elif knot_id=='034':
    ## XYZ COORDINATES
    if mode == 'xyz':
        array0 = []
        array3 = []
        array4 = []

        for k in range(1000):
            arr0=np.load(f'outputs/100_40k_1200_6,2,0,1,1_m4__unknot/task{k}.npz',allow_pickle=True)['xyz']
            arr3=np.load(f'outputs/100_40k_1200_6,2,0,1,1_m4__3_1/task{k}.npz',allow_pickle=True)['xyz']
            arr4=np.load(f'outputs/100_40k_1200_6,2,0,1,1_m4__4_1/task{k}.npz',allow_pickle=True)['xyz']
            
            for m in range(len(arr0)):
                array0.append(arr0[m])
                array3.append(arr3[m])
                array4.append(arr4[m])

        np.savez_compressed('outputs/100k_40k_1200_6,2,0,1,1_m4__unknot_xyz.npz',xyz=np.array(array0, dtype='object'))
        np.savez_compressed('outputs/100k_40k_1200_6,2,0,1,1_m4__3_1_xyz.npz',xyz=np.array(array3, dtype='object'))
        np.savez_compressed('outputs/100k_40k_1200_6,2,0,1,1_m4__4_1_xyz.npz',xyz=np.array(array4, dtype='object'))

    ## STA WRITHE
    if mode == 'writhe':
        sta0 = []
        sta3 = []
        sta4 = []
        
        for k in range(1000):
            wr0=np.load(f'outputs/100_40k_1200_6,2,0,1,1_m4__unknot_wr/writhe{k}.npz',allow_pickle=True)['writhes']
            wr3=np.load(f'outputs/100_40k_1200_6,2,0,1,1_m4__3_1_wr/writhe{k}.npz',allow_pickle=True)['writhes']
            wr4=np.load(f'outputs/100_40k_1200_6,2,0,1,1_m4__4_1_wr/writhe{k}.npz',allow_pickle=True)['writhes']

            for m in range(len(wr0)):
                sta0.append(wr0[m])
                sta3.append(wr3[m])
                sta4.append(wr4[m])

        np.savez_compressed(f'outputs/100k_40k_1200_6,2,0,1,1_m4__unknot_wr_100_2200.npz',sta=np.array(sta0))
        np.savez_compressed(f'outputs/100k_40k_1200_6,2,0,1,1_m4__3_1_wr_100_2200.npz',sta=np.array(sta3))
        np.savez_compressed(f'outputs/100k_40k_1200_6,2,0,1,1_m4__4_1_wr_100_2200.npz',sta=np.array(sta4))
