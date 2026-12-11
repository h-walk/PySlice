import sys,os,time
try:
    import pyslice
except ModuleNotFoundError:
    sys.path.insert(0, '../src')

from pyslice import Loader,grid_from_trajectory,Potential,differ,Probe,Propagate,MultisliceCalculator,HAADFData

import numpy as np

dump="inputs/hBN_truncated.lammpstrj"
dt=.005
types={1:"B",2:"N"}

th = .1 ; L = 5 ; N = 0

#steps = ["generate","propagate","HAADF"]
#steps = ["HAADF"]
steps = ["generate"]


# LOAD MD OUTPUT
trajectory=Loader(dump,timestep=dt,atom_mapping=types).load()
trajectory = trajectory.fold_positions_to_orthogonal_box()
sxyz = trajectory.extent
trajectory = trajectory.slice_positions(x_range=[0,sxyz[0]/30],y_range=[0,sxyz[1]/30])
if L > 1:
    trajectory = trajectory.tile_positions([1,1,L])
#trajectory.plot(view='xy')

if "generate" in steps or "propagate" in steps:
    # TEST GENERATION OF THE POTENTIAL
    positions = trajectory.positions[0]
    atom_types=trajectory.atom_types
    xs,ys,zs,lx,ly,lz=grid_from_trajectory(trajectory,sampling=0.1,slice_thickness=th)
    start = time.time()
    potential_1 = Potential(xs, ys, zs, positions, atom_types, kind="kirkland", projection="infinite")
    potential_1.build()
    dt_1 = time.time()-start
    print("took",dt_1)
    potential_1.plot(view="3d")
    ary_1=potential_1.array  # ".array" converts torch tensor to CPU numpy array automatically if required
    xs,ys,zs,lx,ly,lz=grid_from_trajectory(trajectory,sampling=0.1,slice_thickness=th)
    start = time.time()
    kwargs = {"projection":"finite"}
    if N>0:
        kwargs["layers_per_atom"]=N
    potential_N = Potential(xs, ys, zs, positions, atom_types, kind="kirkland", **kwargs)
    potential_N.build()
    dt_N = time.time()-start
    print("took",dt_N)
    print("dt_N/dt_1",dt_N/dt_1)
    potential_N.plot(view="3d")
    ary_N=potential_N.array
    # Summing finite slices should recover the full projected potential.
    print(np.nanmax(np.sum(np.asarray(ary_1),axis=2)/np.sum(np.asarray(ary_N),axis=2)))

if "propagate" in steps:
    # TEST PROPAGATION
    probe=Probe(xs,ys,mrad=5,eV=100e3)
    result_1 = Propagate(probe,potential_1,onthefly=True)
    result_N = Propagate(probe,potential_N,onthefly=True)
    print(np.nanmax(np.asarray(result_1)/np.asarray(result_N)))

    import matplotlib.pyplot as plt
    for result in [result_1,result_N]:
        ary = np.asarray(result)  # Already numpy array
        ary=ary[0,:,:]
        fig, ax = plt.subplots()
        ax.imshow(np.absolute(np.fft.fftshift(np.fft.fft2(ary)))**.1, cmap="inferno")
        plt.show()

if "HAADF" in steps:
    # TEST USING THE CALCULATOR:
    probe_xs = np.linspace(0,trajectory.extent[0],14)
    probe_ys = np.linspace(0,trajectory.extent[1],16)

    calculator_1=MultisliceCalculator()
    calculator_1.setup(trajectory,aperture=30,voltage_eV=100e3,sampling=.1,slice_thickness=th,probe_xs=probe_xs,probe_ys=probe_ys,projection="infinite")
    exitwaves_1 = calculator_1.run()
    haadf_1=HAADFData(exitwaves_1)
    ary_1=haadf_1.calculateADF(preview=False) # use preview=True to view the collection angles of the ADF detector in reciprocal space
    #haadf_1.plot()

    calculator_N=MultisliceCalculator()
    calculator_N.setup(trajectory,aperture=30,voltage_eV=100e3,sampling=.1,slice_thickness=th,probe_xs=probe_xs,probe_ys=probe_ys,loop_probes=10,projection="finite")
    exitwaves_N = calculator_N.run()
    haadf_N=HAADFData(exitwaves_N)
    ary_N=haadf_N.calculateADF(preview=False) # use preview=True to view the collection angles of the ADF detector in reciprocal space
    haadf_N.plot()

    print(np.nanmax(np.asarray(ary_1)/np.asarray(ary_N)))
