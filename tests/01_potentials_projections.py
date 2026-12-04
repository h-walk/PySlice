import sys,os
try:
    import pyslice
except ModuleNotFoundError:
    sys.path.insert(0, '../src')

from pyslice import Loader,grid_from_trajectory,Potential,differ

import numpy as np

dump="inputs/hBN_truncated.lammpstrj"
dt=.005
types={1:"B",2:"N"}

# LOAD MD OUTPUT
trajectory=Loader(dump,timestep=dt,atom_mapping=types).load()
trajectory = trajectory.fold_positions_to_orthogonal_box()
sxyz = trajectory.extent
trajectory = trajectory.slice_positions(x_range=[0,sxyz[0]/40],y_range=[0,sxyz[1]/40])
#trajectory.plot(view='xy')

# TEST GENERATION OF THE POTENTIAL
positions = trajectory.positions[0]
atom_types=trajectory.atom_types
xs,ys,zs,lx,ly,lz=grid_from_trajectory(trajectory,sampling=0.1,slice_thickness=0.5)
potential_1 = Potential(xs, ys, zs, positions, atom_types, kind="kirkland", layers_per_atom=1)
potential_1.build()
potential_1.plot(view="3d")
ary_1=potential_1.array  # ".array" converts torch tensor to CPU numpy array automatically if required
xs,ys,zs,lx,ly,lz=grid_from_trajectory(trajectory,sampling=0.1,slice_thickness=0.05)
i = np.where(zs < np.amin(trajectory.positions[:,:,2])-.75)[0][-1]
j = np.where(zs > np.amax(trajectory.positions[:,:,2])+.75)[0][0]
zs = zs[i:j]
#dz = zs[1]-zs[0]
#lz += 1
#zs = np.arange(lz//dz)*dz-.5
print(zs,np.amin(trajectory.positions[:,:,2]),np.amax(trajectory.positions[:,:,2]))
potential_3 = Potential(xs, ys, zs, positions, atom_types, kind="kirkland", layers_per_atom=11)
potential_3.build()
potential_3.plot(view="3d")
ary_3=potential_3.array
#ary_3=np.zeros(potential_3.array[:,:,::5].shape)  # ".array" converts torch tensor to CPU numpy array automatically if required
#for i in range(5):
#    print(i)
#    ary_3 += np.asarray(potential_3.array[:,:,i::5])
print(np.nanmax(np.asarray(ary_1)/np.asarray(ary_3)))

#import matplotlib.pyplot as plt
#fig, ax = plt.subplots()
#ax.imshow(np.sum(ary,axis=2), cmap="inferno")
#plt.show()
