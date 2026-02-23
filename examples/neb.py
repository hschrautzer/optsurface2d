from CEnergyLandscape import CEnergyLandscape
import matplotlib.pyplot as plt
import sympy as sp
import numpy as np

# Create the two variables as sympy Symbols
x = sp.Symbol("x")
y = sp.Symbol("y")
# Create a function of these two variables
E = sp.cos(4*x)+sp.cos(4*y)+2#-5*sp.exp(-((x)**2+(y)**2/4))
# Define the instance of the Energy landscape
surface = CEnergyLandscape(expression=E,symbols=[x,y])

# Create grid
x = np.linspace(-1,1,100)
y = np.linspace(-1,1,100)
X, Y = np.meshgrid(x,y)
# Evaluate the above function at the grid points
E = surface.evaluate(x=X,y=Y)

# Use scipy optimize to identify local energy minima on this surface. Within the provided limits the Nx * Ny
# minimizations are initialized with a grid of starting points in the intervals xlims, ylims.
minima = surface.local_minima_2d(xlims=(-1,1),ylims=(-1,1),Nx=10,Ny=10)

# Similar as the above function for minima but identifying first-order SPs. A custom gradient, which inverts the
# gradient along the minimum mode, is used in scipy optimize.
sps = surface.saddle_points_2d(xlims=(-1,1),ylims=(-1,1),Nx=10,Ny=10)

# ----------------- NEB
# Choose two minima:
endpoint1 = minima[0]
endpoint2 = minima[1]

# Construct an initial path as linear interpolation with offset along x.
n_image = 6
initial_path = np.array([endpoint1+n/n_image*(endpoint2-endpoint1)-(n-n_image)*n*np.array([0.03,0]) for n in range(n_image+1)])
# Run the NEB method
neb_path, energies = surface.gneb_2d(initial_path=np.copy(initial_path),initial_stepscale=0.01)

# Visualize
cm = plt.contourf(X,Y,E,cmap="coolwarm",levels=100)
plt.contour(X,Y,E,colors="w",levels=40,linewidths=0.7)

plt.scatter(minima[:,0],minima[:,1],s=30,color="tab:red",label="minimum")
plt.scatter(sps[:,0],sps[:,1],s=30,color="tab:green",label="SP")
# Visualize MEP and NEB method
plt.plot(initial_path[:,0],initial_path[:,1],color="tab:gray",marker="o",markerfacecolor="None",label="initial path",zorder=10)
plt.plot(neb_path[:,0],neb_path[:,1],color="k",marker="o",markerfacecolor="None",label="MEP",zorder=10)
ax_inset_MEP = plt.gca().inset_axes([0.5,0.75,0.5,0.25])
ax_inset_MEP.plot(np.array([n for n in range(n_image+1)]),energies-energies[0],"k-",marker="o")
ax_inset_MEP.set_xlabel("image number")
ax_inset_MEP.set_ylabel("$E-E_0$")
plt.gca().set_aspect("equal")
plt.xlabel("x")
plt.ylabel("y")
plt.legend(loc="lower center")
plt.show()