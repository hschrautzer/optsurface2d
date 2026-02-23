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

# Visualize
cm = plt.contourf(X,Y,E,cmap="coolwarm",levels=100)
plt.contour(X,Y,E,colors="w",levels=40,linewidths=0.7)
plt.gca().set_aspect("equal")
plt.xlabel("x")
plt.ylabel("y")
plt.show()