# Visualize the concepts optimization method for high-dimensional spaces in 2D

During my PhD worked with optimization methods in high-dimensional spaces associated to magnetic systems.
Specifically, with algorithms identifying SPs on a high-dimension energy surface.
When developing such methods it is often useful to visualize the corresponding concepts in two dimensions.
This python file provides a class, which presents an easy to use tool to visualize exemplary two-dimensional surfaces.
With sympy a user-defined function of two variables is initialized and via symbolic computation its gradient and Hessian are computed.
Straightforward implementations of the nudged elastic band method (NEB), the minimum mode following (MMF) and a steepest descent minimization are implemented.

The example folder shows self-explanatory examples of usage.