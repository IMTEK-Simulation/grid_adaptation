> **About this Python version.** This folder is a Python translation of SaltyFFTbox, the original Matlab/Octave code by Cédric Bellis and Renaud Ferrier (see *Authors* and `LICENSE` below). The translation was generated with Claude (Anthropic's AI assistant). It is not the official release by the original authors. All credit for the method and the original code belongs to them. Please cite their paper, listed under *Citing*, when you use it.

SaltyFFTbox is a prototypal Matlab/Octave code for performing adaptive FFT-based homogenization computations in physics (mainly mechanics actually).

# Purpose of the code and workflow

## Context

Computational periodic homogenization consists in solving the Partial Differential Equation (PDE) of interest on a periodic microscopic geometry in order to establish (through some post-processing) the homogeneous equation that model the studied physical phenomenon at the macroscopic scale.

In this code, only the resolution of the PDE is addressed. FFT-based computational homogenization tackles the latter via Fourier discretization, and by taking advantage of the FFT algorithm, as proposed by [Moulinec and Suquet](https://arxiv.org/pdf/2012.08962). FFT solvers are usually less CPU and RAM demanding than Finite Elements or Finite Volumes solvers for the same number of Degrees of Freedom. This advantage is mitigated by the inability to locally refine the grid, which tends to lead to very high numbers of degrees of freedom necessary to represent a given geometry.

This is why was proposed by [Bellis and Ferrier](https://hal.science/hal-04211416v2/) a workflow to adapt the computation grid to a given geometry by moving the grid points (r-adaptation), and to solve PDEs on the resulting non-homogeneous FFT grid.

## Grid density function

The method requires the knowledge of a **target grid density function**, which gives the target relative density of grid points. This grid density function can be obtained through a custom analysis of the geometry or via a preliminary PDE resolution on a regular grid. Examples of both approaches are provided.

## Mesh morphing via Optimal Transport

The **Monge-Ampère Equation** is solved on the grid to make its density to match the prescribed target. The grid points displacement derives from a potential, which makes its rotational equal to zero. The Monge-Ampère resolution is done via FFT by using the very same functions as those used for solving the governing PDEs of the primary physical problem.

CPU-wise, this resolution is a *relatively mild* non-linear computation, with relatively permissive stopping criteria (because exact resolution of the equation is not necessary). The result is that its computational cost is usually lower than physical computations (except for linear statics).

The solver for Monge-Ampère equation is a Newton-Krylov solver, associated to dedicated heuristics. It usually leads to a solution. But when it does not, it blurs the target density function by an increasing factor until achieving convergence. This procedure might cost a bit of computation time, but once again, never to the level of, for example, an incremental elasto-plastic computation on the same grid.

## FFT computation on an inhomogeneous grid

On the adapted grid, one can modify the target PDE through the inhomogeneous transformation **Jacobian**. This modified PDE, formulated on a regular grid, can be solved via FFT.

# Organization of the code

* `Functions` -- Low-level utilities (differential operators, FFT tools, solvers etc.) and the optimal morphing scripts, which solve the Monge-Ampère equation.
* `ImageMorphing` -- An accessory and ludic series of scripts that distort regular grids to make their density to match the grey levels of a custom image.
* `physicalSolvers` -- Series of solvers dedicated to specific physical equations, on uniform or non uniform grids.
* `PhysicalComputationsExamples` -- Launchable scripts that use optimal transport and then use the deformed grid to solve various physical problems.

**Note on Voigt notation**: all symmetric tensors are stored via a notation that ressembles Voigt notation (and that is referred to as Voigt notation in the code's comments) with the particularity that no factor 2 nor sqrt(2) is used. For example a 3x3 symmetric tensor A is stored in a vector of size 6 : (a11,a22,a33,a12,a13,a23).

# Known bugs

* Some small part of the code do not work for 3D test cases.
* The development is usually done on Matlab. As a result, Octave compatibility is not fully validated.

# More info

## Authors

* Cédric Bellis, <bellis@lma.cnrs-mrs.fr>
* Renaud Ferrier, <renaud.ferrier@emse.fr>

## Citing

If you use SaltyFFTbox for your research, please cite [this paper](https://hal.science/hal-04211416v2/).

## About the name

SaltyFFTbox might also be referred to as NaClFFTbox, which is Not another [CraFT](https://lma-software-craft.cnrs.fr/)-like FFT box.
