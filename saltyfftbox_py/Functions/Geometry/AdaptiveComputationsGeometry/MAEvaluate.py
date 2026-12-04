# ------------------------------------------------------------------------------
# SaltyFFTbox -- Python translation of the original Matlab/Octave code
# Python translation generated with Claude (Anthropic AI assistant)
# Original authors: Cédric Bellis  <bellis@lma.cnrs-mrs.fr>
#                   Renaud Ferrier <renaud.ferrier@emse.fr>
# Copyright (c) 2024 Cédric Bellis and Renaud Ferrier -- MIT License (see LICENSE)
# If you use SaltyFFTbox for your research, please cite:
#   C. Bellis and R. Ferrier, https://hal.science/hal-04211416v2/
# ------------------------------------------------------------------------------

# Evaluate Monge-Ampere RHS and Hessian matrix. /!\ This only works in 2D

# @input
#  phi    : displacement potential. [ux,uy] = grad(phi)
#  grid0  : undeformed grid
#  target : target density function
#  bounds : boundaries of the computation domain
#  hermite: if true, use Hermite interpolation. Else, use Lagrange
#
# @output
#  rhs : right hand side for one step of the Monge-Ampère resolution
#  M   : left hand side

import copy
import numpy as np
from grad import grad
from hessian import hessian
from hessian3D import hessian3D
from pixelsInterpolation import pixelsInterpolation
from voxelsInterpolation import voxelsInterpolation

def MAEvaluate(phi,grid0,target,bounds,hermite=False):

    is3d = False
    if hasattr(bounds,'zmin'): is3d = True # Detect 3D or 2D

    gphi = grad(phi,grid0)
    x = grid0.X + gphi[:,:,:,0]
    y = grid0.Y + gphi[:,:,:,1]

    # Create grid structure. TODO: something more efficient?
    gridm = copy.copy(grid0); gridm.X = x; gridm.Y = y

    if is3d:
       z = grid0.Z + gphi[:,:,:,2]; gridm.Z = z
       targetm = voxelsInterpolation( grid0, gridm, target, bounds, hermite )
    else:
       targetm = pixelsInterpolation( grid0, gridm, target, bounds, hermite )

    # Normalization to ensure that the average of target is 1
    targetrenormalized = targetm*(np.sum(1/targetm)/grid0.nelems)

    if is3d:
       Hphi = hessian3D(phi,grid0) # 3D Hessian

       # 3x3 determinant: D = a11 a22 a33 + 2 a12 a13 a23 - a33 a12^2 - a22 a13^2 - a11 a23^2
       detIpHphi = ((1+Hphi[:,:,:,0])*(1+Hphi[:,:,:,1])*(1+Hphi[:,:,:,2]) + 2 * Hphi[:,:,:,3]*Hphi[:,:,:,4]*Hphi[:,:,:,5]
                   - (1+Hphi[:,:,:,2])*Hphi[:,:,:,3]**2 - (1+Hphi[:,:,:,1])*Hphi[:,:,:,4]**2 - (1+Hphi[:,:,:,0])*Hphi[:,:,:,5]**2)

       # Comatrix.
       M = np.zeros((grid0.N1,grid0.N2,grid0.N3,6)) # Components 11 22 33 12 13 23

       M[:,:,:,0] = (1+Hphi[:,:,:,1])*(1+Hphi[:,:,:,2]) - Hphi[:,:,:,5]**2
       M[:,:,:,1] = (1+Hphi[:,:,:,0])*(1+Hphi[:,:,:,2]) - Hphi[:,:,:,4]**2
       M[:,:,:,2] = (1+Hphi[:,:,:,0])*(1+Hphi[:,:,:,1]) - Hphi[:,:,:,3]**2
       M[:,:,:,3] = - (Hphi[:,:,:,3]*(1+Hphi[:,:,:,2]) - Hphi[:,:,:,5]*Hphi[:,:,:,4])
       M[:,:,:,4] = Hphi[:,:,:,3]*Hphi[:,:,:,5] - (1+Hphi[:,:,:,1])*Hphi[:,:,:,4]
       M[:,:,:,5] = - ((1+Hphi[:,:,:,0])*Hphi[:,:,:,5] - Hphi[:,:,:,3]*Hphi[:,:,:,4])
    else:
       Hphi = hessian(phi,grid0) # 2D Hessian

       detIpHphi = (1+Hphi[:,:,:,0])*(1+Hphi[:,:,:,1])-Hphi[:,:,:,2]**2

       # Comatrix
       M = np.zeros((grid0.N1,grid0.N2,grid0.N3,3)) # Components 11 22 12

       M[:,:,:,0] = (1+Hphi[:,:,:,1])
       M[:,:,:,1] = (1+Hphi[:,:,:,0])
       M[:,:,:,2] = -Hphi[:,:,:,2]

    rhs = -detIpHphi + 1/targetrenormalized
    return rhs,M
