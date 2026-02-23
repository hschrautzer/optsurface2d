r"""
Module contains class for computing and visualizing properties of 2d energy landscapes
"""
import numpy as np
import pandas as pd
import sympy as sp
import scipy as sc
from typing import List, Tuple, Callable, Union
from copy import deepcopy
from pathlib import Path


class CEnergyLandscape:
    r"""
    Class for computing and visualizing properties of 2d energy landscapes
    """

    def __init__(self, expression: sp.Expr, symbols: List[sp.Symbol]) -> None:
        r"""
        Initializes the energy landscape with a sympy expression
        :param expression: a sympy expression defining the energy function
        :param symbols: the list of symbols defined in the above expression
        """
        self._expression = expression
        self._symbols = symbols
        for symbol in self._symbols:
            if symbol not in self._expression.free_symbols:
                raise ValueError("Symbol is not contained in Expression")
        for symbol in self._expression.free_symbols:
            if symbol not in self._symbols:
                raise ValueError("There is a free variable in the expression not listed in symbols input.")
        self._func = sp.lambdify(tuple(self._symbols), self._expression)
        self._gradexpr, self._gradfunc = self._define_gradient()
        self._hessexpr, self._hessfunc = self._define_hessian()

    def _define_gradient(self) -> Tuple[List[sp.Expr], List[Callable]]:
        r"""
        Defines the gradient of the objective function.
        :return: the sympy expression as well as the lambdified version
        """
        grad_components = []
        gradfunc_components = []
        for idx, symbol in enumerate(self._symbols):
            grad_components.append(sp.diff(self._expression, symbol))
            gradfunc_components.append(sp.lambdify(tuple(self._symbols), grad_components[idx]))
        return grad_components, gradfunc_components

    def _define_hessian(self) -> Tuple[List[List[Union[None, sp.Expr]]], List[List[Union[None, Callable]]]]:
        r"""
        Defines the hessian of the objective function
        :return: row by row the elements of the hessian. E.g. for Symbols x,y,z:
        [dxx,dxy,dxz,dyx,dyy,dyz,dzx,dzy,dzz], returns lambdified as well as sympy expression
        """
        hess_components, hessfunc_components = [], []
        for _ in self._symbols:
            l = []
            for d in self._symbols:
                l.append(None)
            hess_components.append(deepcopy(l))
            hessfunc_components.append(deepcopy(l))
        for i, symbol in enumerate(self._symbols):
            for j, symbol2 in enumerate(self._symbols):
                hess_components[i][j] = sp.diff(self._expression, symbol, symbol2)
                hessfunc_components[i][j] = sp.lambdify(tuple(self._symbols), hess_components[i][j])
        return hess_components, hessfunc_components

    def evaluate_eigs(self, **kwargs: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
        r"""
        Calculates the eigenvalues of the hessian
        """
        l_input_arrays = []
        for symbol in self._symbols:
            if f"{symbol}" not in kwargs:
                raise ValueError(f"Input array for {symbol} is missing")
            l_input_arrays.append(kwargs.get(f"{symbol}"))
        full_hessian = np.zeros((*np.shape(l_input_arrays[0]), len(self._symbols), len(self._symbols)))
        for i in range(len(self._symbols)):
            for j in range(len(self._symbols)):
                full_hessian[:, :, i, j] = self._hessfunc[i][j](*l_input_arrays)
        evals, evecs = np.linalg.eigh(full_hessian)
        return evals, evecs

    def evaluate_modified_grad(self, **kwargs: np.ndarray):
        r"""
        Evaluates the modified gradient field in terms of the lowest eigenvector transformation
        """
        l_evals, l_evecs = self.evaluate_eigs(**kwargs)
        l_lowest_evecs = l_evecs[:, :, :, 0]
        l_grad_comps = self.evaluate_grad(**kwargs)
        l_mod_grad = np.zeros(np.shape(l_lowest_evecs))
        for idx, comp in enumerate(l_grad_comps):
            l_mod_grad[:, :, idx] = comp
        dot_product_evec0_grad = np.sum(l_mod_grad * l_lowest_evecs, axis=-1, keepdims=True)
        return l_mod_grad - 2 * dot_product_evec0_grad * l_lowest_evecs

    def evaluate_modified2_grad(self, **kwargs: np.ndarray):
        r"""
        Evaluates the modified gradient field in terms of the second lowest eigenvector transformation
        """
        l_evals, l_evecs = self.evaluate_eigs(**kwargs)
        l_scndlowest_evecs = l_evecs[:, :, :, 1]
        l_grad_comps = self.evaluate_grad(**kwargs)
        l_mod_grad = np.zeros(np.shape(l_scndlowest_evecs))
        for idx, comp in enumerate(l_grad_comps):
            l_mod_grad[:, :, idx] = comp
        dot_product_evec0_grad = np.sum(l_mod_grad * l_scndlowest_evecs, axis=-1, keepdims=True)
        return l_mod_grad - 2 * dot_product_evec0_grad * l_scndlowest_evecs

    def evaluate_grad(self, **kwargs: np.ndarray) -> Tuple[np.ndarray]:
        r"""
        Evaluate the gradient of the function based on 1d arrays of the symbols. The keys have to match the symbols
        """
        l_input_arrays = []
        for symbol in self._symbols:
            if f"{symbol}" not in kwargs:
                raise ValueError(f"Input array for {symbol} is missing")
            l_input_arrays.append(kwargs.get(f"{symbol}"))
        l_grad_components = []
        for gradfunc in self._gradfunc:
            l_grad_components.append(gradfunc(*l_input_arrays))
        return tuple(l_grad_components)

    def evaluate_grad_magnitude(self, **kwargs: np.ndarray) -> np.ndarray:
        r"""
        Evaluate the magnitude of the gradient based on 1d arrays of symbols. The keys have to match the symbols
        """
        m = np.zeros(np.shape(kwargs.get(f"{self._symbols[0]}")))
        for grad_comp in self.evaluate_grad(**kwargs):
            m = m + grad_comp ** 2
        return np.sqrt(m)

    def evaluate(self, **kwargs: np.ndarray) -> np.ndarray:
        r"""
        Evaluates the function based on 1d arrays of the symbols. The keys have to match the symbols
        """
        l_input_arrays = []
        for symbol in self._symbols:
            if f"{symbol}" not in kwargs:
                raise ValueError(f"Input array for {symbol} is missing")
            l_input_arrays.append(kwargs.get(f"{symbol}"))
        return self._func(*l_input_arrays)

    def steepest_descent_2d(self, startpoint: np.ndarray, max_iter: int = 100, tol: float = 1.0e-12,
                            initial_stepscale: float = 0.1, i_barzilai_borwein: bool = False,
                            min_grad_thres: Union[None, float] = None) -> Tuple[List[np.ndarray], List[np.ndarray]]:
        r"""
        Calculates the steepest descent path from a given startpoint in a 2d system. Using Barzilai-Borwein method.

        :param startpoint: single array of length 2 representing the start point
        :param max_iter: Maximum number of iterations
        :param tol: Convergence criterium
        :param initial_stepscale: Initial stepscale
        :param i_barzilai_borwein: If step scaling via Barzilai Borwein is applied
        :param min_grad_thres: If gradient falls below this threshold the gradient will be rescaled to this threshold.
            If None this scaling wont be applied.
        :return: A series of visited points and the corresponding gradients
        """
        i_min_grad_thres = False
        if min_grad_thres is not None:
            i_min_grad_thres = True
        current_stepscale = initial_stepscale
        current_point = startpoint
        previous_point = current_point
        current_grad = np.array([gradfunc(*[startpoint[0], startpoint[1]]) for gradfunc in self._gradfunc])
        previous_grad = current_grad
        point_series = [current_point]
        gradient_series = [current_grad]
        for ii in range(max_iter):
            if np.linalg.norm(current_grad) <= tol:
                print(f"Reached convergence at iter: {ii}")
                return point_series, gradient_series
            # Update Stepsize
            if ii >= 1:
                if i_barzilai_borwein:
                    current_stepscale = (np.abs(np.dot(current_point - previous_point, current_grad - previous_grad)) /
                                         np.linalg.norm(current_grad - previous_grad))
                elif i_min_grad_thres:
                    if np.linalg.norm(current_grad) <= min_grad_thres:
                        current_grad = min_grad_thres * current_grad / np.linalg.norm(current_grad)
            # Update Point
            previous_point = current_point
            current_point = current_point - current_stepscale * current_grad
            # Update Grad
            previous_grad = current_grad
            current_grad = np.array([gradfunc(*[current_point[0], current_point[1]]) for gradfunc in self._gradfunc])
            # Add to series
            point_series.append(current_point)
            gradient_series.append(current_grad)
        return point_series, gradient_series

    def mmf_2d(self, startpoint: np.ndarray, max_iter: int = 100, tol: float = 1.0e-12, initial_stepscale: float = 0.1,
               mode_inv_index: int = 1) -> Tuple[List[np.ndarray], List[np.ndarray]]:
        r"""
        Calculates the mmf sp search path from a given startpoint in a 2d system.

        :param startpoint: single array of length 2 representing the start point
        :param max_iter: Maximum number of iterations
        :param tol: Convergence criterium
        :param initial_stepscale: Initial stepscale
        :param mode_inv_index: The index of the mode for the force transformation (default 1)
        :return: A series of visited points and the corresponding step directions
        """
        if mode_inv_index not in [1, 2]:
            raise ValueError("mode_inv_index can only be 1 or 2.")
        current_stepscale = initial_stepscale
        current_point = startpoint
        previous_point = current_point
        if mode_inv_index == 1:
            current_modgrad = self.evaluate_modified_grad(x=np.array([[startpoint[0]]]),
                                                          y=np.array([[startpoint[1]]]))[0, 0, :]
        else:
            current_modgrad = self.evaluate_modified2_grad(x=np.array([[startpoint[0]]]),
                                                           y=np.array([[startpoint[1]]]))[0, 0, :]
        previous_modgrad = current_modgrad
        point_series = [current_point]
        gradient_series = [current_modgrad]
        for ii in range(max_iter):
            if np.linalg.norm(current_modgrad) <= tol:
                print(f"Reached convergence at iter: {ii}")
                return point_series, gradient_series
            # Update Point
            previous_point = current_point
            current_point = current_point - current_stepscale * current_modgrad
            # Update Grad
            previous_grad = current_modgrad
            if mode_inv_index == 1:
                current_modgrad = self.evaluate_modified_grad(x=np.array([[current_point[0]]]),
                                                              y=np.array([[current_point[1]]]))[0, 0, :]
            else:
                current_modgrad = self.evaluate_modified2_grad(x=np.array([[current_point[0]]]),
                                                               y=np.array([[current_point[1]]]))[0, 0, :]
            # Add to series
            point_series.append(current_point)
            gradient_series.append(current_modgrad)
        if ii == max_iter - 1:
            print("Iteration exceeded.")
        return point_series, gradient_series

    def mf_2d(self, startpoint: np.ndarray, max_iter: int = 100, stepscale: float = 0.1,
              sign_initial_evec: float = 1.0,start_mode_index: int = 0,
              save_info_out: Union[Path, None] = None) -> Tuple[List[np.ndarray], List[np.ndarray]]:
        r"""
        Calculates the mode following from a given startpoint in a 2d system.

        :param startpoint: single array of length 2 representing the start point
        :param max_iter: Maximum number of iterations
        :param stepscale: Euler step length
        :param sign_initial_evec: Will be multiplied to initial eigenvector
        :param start_mode_index: The index of the mode followed in the first iteration
        :param save_info_out: Save the MF data to file
        :return: A series of visited points and the used eigenvectors
        """
        if save_info_out is not None:
            data_out = {"Iteration": [], "x": [], "y": [], "energy": [],"eig1":[],"eig2":[],
                        "followed_evec_index": [], "vf_x": [], "vf_y": [],
                        "v1_x": [], "v1_y": [], "v2_x": [], "v2_y": []}
        else:
            data_out = None
        if start_mode_index not in [0, 1]:
            raise ValueError("start_mode_index can only be 0 or 1.")
        current_stepscale = stepscale
        current_mode_index = start_mode_index
        current_point = startpoint
        evals, evecs = self.evaluate_eigs(x=np.array([[current_point[0]]]), y=np.array([[current_point[1]]]))
        current_evec = evecs[0, 0, :, current_mode_index] * sign_initial_evec
        point_series = [current_point]
        evec_series = [current_evec]
        for ii in range(1,max_iter):
            if save_info_out is not None:
                data_out["Iteration"].append(ii)
                data_out["x"].append(current_point[0])
                data_out["y"].append(current_point[1])
                evalinputdict = {str(symb): current_point[idx] for idx,symb in enumerate(self._symbols)}
                data_out["energy"].append(self.evaluate(**evalinputdict))
                data_out["eig1"].append(evals[0,0,0])
                data_out["eig2"].append(evals[0,0,1])
                data_out["followed_evec_index"].append(current_mode_index)
                data_out["vf_x"].append(current_evec[0])
                data_out["vf_y"].append(current_evec[1])
                data_out["v1_x"].append(evecs[0, 0, 0, 0])
                data_out["v1_y"].append(evecs[0, 0, 1, 0])
                data_out["v2_x"].append(evecs[0, 0, 0, 1])
                data_out["v2_y"].append(evecs[0, 0, 1, 1])
            # Update Point
            current_point = current_point + current_stepscale * current_evec
            # Recalculate eigenvectors
            evals, evecs = self.evaluate_eigs(x=np.array([[current_point[0]]]), y=np.array([[current_point[1]]]))
            evec1 = evecs[0, 0, :, 0]
            evec2 = evecs[0, 0, :, 1]
            # Mode Tracking
            if np.abs(np.dot(current_evec,evec1))>=np.abs(np.dot(current_evec,evec2)):
                evec_candidate = evec1
                current_mode_index = 1
            else:
                evec_candidate = evec2
                current_mode_index = 2
            # Identify sign
            if np.dot(evec_candidate,current_evec)<0:
                evec_candidate *= -1
            current_evec = evec_candidate
            # Add to series
            point_series.append(current_point)
            evec_series.append(current_evec)
        if ii == max_iter - 1:
            print("Iteration exceeded.")
        if save_info_out is not None:
            pd.DataFrame(data=data_out).to_csv(save_info_out,index=False)
        return point_series, evec_series

    def gneb_2d(self, initial_path: np.ndarray, max_iter=100, initial_stepscale: float = 0.1, spring: float = 0.1,
                tol: float = 1.0e-6, i_vpo: bool = False, vpo_mass: float = 1.0) -> Tuple[np.ndarray, np.ndarray]:
        r"""
        2D version of GNEB.

        :param initial_path: Array of points for the initial path.
        :param spring: spring constant
        :param tol: convergence tolerance
        :param i_vpo: Whether VPO algorithm shall be applied. The initial stepscale will be used as time step.
        :param vpo_mass: Virtual mass for vpo algorithm.
        """

        def calculate_tangents(path: np.ndarray, energies: np.ndarray) -> np.ndarray:
            r"""
            Calculates the tangents
            """
            # Tangents
            tangents = np.zeros(np.shape(path))
            for n in range(len(path)):
                if n == 0:
                    tangents[n, :] = path[n + 1, :] - path[n, :]
                elif n == (len(path) - 1):
                    tangents[n, :] = path[n, :] - path[n - 1, :]
                else:
                    e_current = energies[n]
                    e_previous = energies[n - 1]
                    e_next = energies[n + 1]
                    if (e_next > e_current) and (e_current > e_previous):
                        tangents[n, :] = path[n + 1, :] - path[n, :]
                    elif (e_previous > e_current) and (e_current > e_next):
                        tangents[n, :] = path[n, :] - path[n - 1, :]
                    else:
                        pt_forward = path[n + 1, :] - path[n, :]
                        pt_backward = path[n, :] - path[n - 1, :]
                        dumax = abs(e_next - e_current)
                        dumin = abs(e_previous - e_current)
                        if (dumax < dumin):
                            tmp = dumax
                            dumax = dumin
                            dumin = tmp
                        if (e_next > e_previous):
                            tangents[n, :] = dumax * pt_forward + dumin * pt_backward
                        elif (e_previous == e_current) and (e_current == e_next):
                            tangents[n, :] = pt_backward + pt_forward
                        else:
                            tangents[n, :] = dumin * pt_forward + dumax * pt_backward
                tangents[n, :] = tangents[n, :] / np.linalg.norm(tangents[n, :])
            return tangents

        def calculate_perp_forces(forces: np.ndarray, tangents: np.ndarray) -> np.ndarray:
            r"""
            Calculates the forces perpendicular to the path tangent
            """
            forces_perp = np.zeros(np.shape(forces))
            for n in range(len(forces)):
                forces_perp[n, :] = forces[n, :] - np.dot(forces[n, :], tangents[n, :]) * tangents[n, :]
            return forces_perp

        def calculate_cumulated_pathlength(path: np.ndarray) -> np.ndarray:
            r"""
            Calculate the distances of all images to startpoint
            """
            pathlen = np.zeros(len(path))
            for n in range(1, len(path)):
                pathlen[n] = pathlen[n - 1] + np.linalg.norm(path[n, :] - path[n - 1, :])
            return pathlen

        def calculate_gnebforces(path: np.ndarray, energies: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
            r"""
            Calculates the full gneb forces
            """
            grads = self.evaluate_grad(x=np.array(path[:, 0]), y=np.array(path[:, 1]))
            forces = -1.0 * np.stack((grads[0], grads[1]), axis=-1)
            tangents = calculate_tangents(path=path, energies=energies)
            perpendicular_forces = calculate_perp_forces(forces=forces, tangents=tangents)
            cumulated_pathlengths = calculate_cumulated_pathlength(path=path)
            gneb_forces = np.zeros(np.shape(forces))
            for n in range(1, len(initial_path) - 1):
                gneb_forces[n, :] = perpendicular_forces[n, :] - spring * (
                        cumulated_pathlengths[n + 1] - cumulated_pathlengths[n]) * tangents[n, :]
            return gneb_forces

        def max_force_comp(gneb_forces: np.ndarray) -> float:
            max_fcomp = np.linalg.norm(gneb_forces[0, :])
            for n in range(1, len(gneb_forces)):
                curr_fcomp = np.linalg.norm(gneb_forces[n, :])
                if curr_fcomp >= max_fcomp:
                    max_fcomp = curr_fcomp
            return max_fcomp

        path = initial_path
        energies = self.evaluate(x=np.array((path[:, 0])), y=np.array(path[:, 1]))
        gneb_forces = calculate_gnebforces(path=path, energies=energies)
        if i_vpo:
            b_vectors_vpo = np.zeros(np.shape(gneb_forces))
            velocities_vpo = np.zeros(np.shape(gneb_forces))
        curr_conv_crit = max_force_comp(gneb_forces=gneb_forces)
        ii = 0
        for ii in range(max_iter):
            if curr_conv_crit <= tol:
                print(f"Reached convergence at iter: {ii}")
                return path, energies
            for n in range(1, len(path) - 1):
                if i_vpo:
                    step = np.asarray([0, 0])
                    step = velocities_vpo[n, :] * initial_stepscale + (
                                initial_stepscale ** 2 / (2.0 * vpo_mass)) * gneb_forces[n, :]
                    b_vectors_vpo[n, :] = velocities_vpo[n, :] + (initial_stepscale / (2.0 * vpo_mass)) * gneb_forces[n,
                                                                                                          :]
                    path[n, :] = path[n, :] + step
                else:
                    path[n, :] = path[n, :] + gneb_forces[n, :] * initial_stepscale
            energies = self.evaluate(x=np.array((path[:, 0])), y=np.array(path[:, 1]))
            gneb_forces = calculate_gnebforces(path=path, energies=energies)
            curr_conv_crit = max_force_comp(gneb_forces=gneb_forces)
            if i_vpo:
                for n in range(1, len(path) - 1):
                    velocities_vpo[n, :] = b_vectors_vpo[n, :] + (initial_stepscale / (2.0 * vpo_mass)) * gneb_forces[n,
                                                                                                          :]
                vF = 0.0
                FF = 0.0
                for n in range(1, len(path) - 1):
                    vF += np.dot(velocities_vpo[n, :], gneb_forces[n, :])
                    FF += np.dot(gneb_forces[n, :], gneb_forces[n, :])
                if vF > 0:
                    velocities_vpo = vF / FF * gneb_forces
                else:
                    velocities_vpo = np.zeros(np.shape(gneb_forces))
        if ii == max_iter - 1:
            print("Iteration exceeded.")
            print(f"max. Torque: {curr_conv_crit}")
        return path, energies

    def saddle_points_2d(self, xlims: Tuple[float, float], ylims: Tuple[float, float], Nx: int = 10, Ny: int = 10,
                         method: str = 'SLSQP', tol: float = 1.0e-12, unique_decimals: int = 3) -> np.ndarray:
        r"""
        For a grid of starting points defined by the limits of the coordinates and the number of points in each
        coordinate. Will perform local minimization calculations on this grid and will return only the unique minima
        (since several calculations will end up on the same point). The local minimization is performed with a custom
        gradient, equal to the modified force.

        :param xlims: limits of the xrange
        :param ylims: limits of the yrange
        :param Nx: number of points in xrange
        :param Ny: number of points in yrange
        :param method: minimization method (wrapper for scipy.optimize.minimize method descriptor)
        :param tol: convergence criterium
        """
        xx = np.linspace(xlims[0], xlims[1], Nx)
        yy = np.linspace(ylims[0], ylims[1], Ny)
        X, Y = np.meshgrid(xx, yy)
        solutions = np.zeros((Nx * Ny, 2))
        symbols = self._symbols[:2]

        def objective_grad_magnitude_helper(r: np.ndarray) -> Callable:
            r"""
            Helper function for building a Callable taking a 2d point and yielding the function returning the magnitude
            of the gradient.
            """
            kwargs = {str(symbols[0]): r[0], str(symbols[1]): r[1]}
            m = 0
            for grad_comp in self.evaluate_grad(**kwargs):
                m = m + grad_comp ** 2
            return np.sqrt(m)

        def custom_gradient_helper(r: np.ndarray) -> Callable:
            r"""
            Helper function for defining the modified force (gradient)
            """
            kwargs = {str(symbols[0]): np.array([[r[0]]]), str(symbols[1]): np.array([[r[1]]])}
            l_evals, l_evecs = self.evaluate_eigs(**kwargs)
            l_lowest_evec = l_evecs[:, :, :, 0]
            l_grad_comps = self.evaluate_grad(**kwargs)
            l_mod_grad = np.zeros(np.shape(l_lowest_evec))
            for idx, comp in enumerate(l_grad_comps):
                l_mod_grad[:, :, idx] = comp
            dot_product_evec0_grad = np.sum(l_mod_grad * l_lowest_evec, axis=-1, keepdims=True)
            return l_mod_grad - 2 * dot_product_evec0_grad * l_lowest_evec

        for i in range(X.shape[0]):
            for j in range(X.shape[1]):
                solutions[i * Ny + j, :] = sc.optimize.minimize(objective_grad_magnitude_helper,
                                                                np.array([X[i, j], Y[i, j]]),
                                                                jac=custom_gradient_helper, method=method, tol=tol).x
        # Filter solutions to points within range
        solutions = solutions[xlims[0] <= solutions[:, 0]]
        solutions = solutions[ylims[0] <= solutions[:, 1]]
        solutions = solutions[solutions[:, 0] <= xlims[1]]
        solutions = solutions[solutions[:, 1] <= ylims[1]]

        # Use numpy.unique to remove duplicates
        unique_points, indices = np.unique(np.round(solutions, unique_decimals), axis=0, return_index=True)
        return unique_points

    def local_minima_2d(self, xlims: Tuple[float, float], ylims: Tuple[float, float], Nx: int = 10, Ny: int = 10,
                        method: str = 'SLSQP', tol: float = 1.0e-12, unique_decimals: int = 3) -> np.ndarray:
        r"""
        For a grid of starting points defined by the limits of the coordinates and the number of points in each
        coordinate. Will perform local minimization calculations on this grid and will return only the unique minima
        (since several calculations will end up on the same point).

        :param xlims: limits of the xrange
        :param ylims: limits of the yrange
        :param Nx: number of points in xrange
        :param Ny: number of points in yrange
        :param method: minimization method (wrapper for scipy.optimize.minimize method descriptor)
        """
        xx = np.linspace(xlims[0], xlims[1], Nx)
        yy = np.linspace(ylims[0], ylims[1], Ny)
        X, Y = np.meshgrid(xx, yy)
        solutions = np.zeros((Nx * Ny, 2))

        def func_helper(r: np.ndarray) -> Callable:
            r"""
            Function for reformulation of input arguments for lambdified version of sympys function
            """
            return self._func(r[0], r[1])

        for i in range(X.shape[0]):
            for j in range(X.shape[1]):
                solutions[i * Ny + j, :] = sc.optimize.minimize(func_helper, np.array([X[i, j], Y[i, j]]),
                                                                method=method, tol=tol).x
            # Filter solutions to points within range
        solutions = solutions[xlims[0] <= solutions[:, 0]]
        solutions = solutions[ylims[0] <= solutions[:, 1]]
        solutions = solutions[solutions[:, 0] <= xlims[1]]
        solutions = solutions[solutions[:, 1] <= ylims[1]]
        # Use numpy.unique to remove duplicates
        unique_points, indices = np.unique(np.round(solutions, unique_decimals), axis=0, return_index=True)
        return unique_points
