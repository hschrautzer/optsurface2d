from CEnergyLandscape import CEnergyLandscape
import matplotlib.pyplot as plt
import sympy as sp
import numpy as np

# Create the two variables as sympy Symbols
x = sp.Symbol("x")
y = sp.Symbol("y")
# Create a function of these two variables
E = sp.cos(4*x)+sp.cos(4*y)+2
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

# Visualize
cm = plt.contourf(X,Y,E,cmap="coolwarm",levels=100)
plt.contour(X,Y,E,colors="w",levels=40,linewidths=0.7)

plt.scatter(minima[:,0],minima[:,1],s=30,color="tab:red",label="minimum",zorder=10)
plt.scatter(sps[:,0],sps[:,1],s=30,color="tab:green",label="SP",zorder=10)

plt.gca().set_aspect("equal")
plt.xlabel("x")
plt.ylabel("y")
plt.legend()
plt.show()