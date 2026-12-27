# ## Packages
import numpy as np
import random
import sys
from knotgridrand.knot_structures import dictify, array_knot
from knotgridrand.grid import get_grid, grid_path_3d
from knotgridrand.randomisation import randomise

# ## Body
task_id = int(sys.argv[1])
knot_id = sys.argv[2]       # knot_id is a string that specifies the knot type to be randomised, e.g. unknot, 3_1 or 4_1. 
                            # can be modified along with the script to take a list of knot_ids to randomise multiple knots in one run.

# Unknot of similar scale to other knots
if knot_id=='unknot':
    grid_points = np.vstack((grid_path_3d([-10,-10,0],[10,-10,0])[1:],
                             grid_path_3d([10,-10,0],[10,10,0])[1:],
                             grid_path_3d([10,10,0],[-10,10,0])[1:],
                             grid_path_3d([-10,10,0],[-10,-10,0])[1:]))
else:
    base_knots = np.load("base_knots_sf20_10crossings.npz")
    grid_points = get_grid(knot_id, base_knots)

def main(task_id):
    alpha, beta, gamma, theta, phi = 6, 2, 0, 1,1
    T=1200
    t=40000
    next_key = 10000
    mod=4

    base_seed = 123456 + task_id*1000
    knots=[]
    
    for k in range(100):
        seed = base_seed + k
        random.seed(seed)
        np.random.seed(seed)
        
        grid_dict, forward_map, backward_map, grid_dict_check = dictify(grid_points)
        
        grid_dict, forward_map, backward_map, grid_dict_check, next_key, states, energies, lengths = randomise(grid_dict, forward_map, backward_map, grid_dict_check, t, next_key, T, mod,alpha, beta, gamma, theta, phi)
        
        knot_k = array_knot(grid_dict,forward_map)
        knots.append(knot_k)

    np.savez_compressed(f'outputs/100_40k_1200_6,2,0,1,1_m4__{knot_id}/task{task_id}.npz', xyz=np.array(knots, dtype='object'))
    
if __name__ == "__main__":
    task_id = int(sys.argv[1])
    main(task_id)