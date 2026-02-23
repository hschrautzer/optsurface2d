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

# ----------------- MMF
# Choose a starting point:
start = np.array([-0.6,-0.5])

# Apply mmf
mmf_points, modgrads = surface.mmf_2d(startpoint=start,initial_stepscale=0.01)

# Apply steepest descent
sp = sps[0] + np.asarray([0.0,0.01])
sd, grads = surface.steepest_descent_2d(startpoint=sp,initial_stepscale=0.05)
sd = np.asarray(sd)

# Visualize
cm = plt.contourf(X,Y,E,cmap="coolwarm",levels=100)
plt.contour(X,Y,E,colors="w",levels=40,linewidths=0.7)

plt.scatter(minima[:,0],minima[:,1],s=30,color="tab:red",label="minimum",zorder=5)
plt.scatter(sps[:,0],sps[:,1],s=30,color="tab:green",label="SP",zorder=5)

# Visualize MMF and descent
for idx, p in enumerate(mmf_points):
    plt.plot(p[0],p[1],marker="o",linestyle="None",markersize=3,color="k")
plt.plot(sd[:,0],sd[:,1],"k--",label="steepest descent")

plt.text(-0.55,-0.4,"mmf points")

plt.gca().set_aspect("equal")
plt.xlabel("x")
plt.ylabel("y")
plt.legend(loc="lower center")
plt.show()