import numpy as np
import sys
from knotgridrand.misc import add_pts, sta_writhe

task_id = int(sys.argv[1])
knot_id = sys.argv[2]       # knot_id is a string that specifies the knot type, e.g. unknot, 3_1 or 4_1. 
                            # can be modified along with the script to take a list of knot_ids to compute
                            # the writhes of multiple knots in one run.


def main(task_id):
    knots = np.load(f'outputs/100_40k_1200_6,2,0,1,1_m4__{knot_id}/task{task_id}.npz',allow_pickle=True)['xyz']
    target=2200
    writhes=[]

    for k in knots:
        writhes.append(sta_writhe(add_pts(knots[k],target),100))

    np.savez_compressed(f'outputs/100_40k_1200_6,2,0,1,1_m4__{knot_id}_wr/writhe{task_id}.npz', writhes=np.array(writhes))
    
if __name__ == "__main__":
    task_id = int(sys.argv[1])
    main(task_id)

