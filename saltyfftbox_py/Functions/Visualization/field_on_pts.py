# ------------------------------------------------------------------------------
# SaltyFFTbox -- Python translation of the original Matlab/Octave code
# Python translation generated with Claude (Anthropic AI assistant)
# Original authors: Cédric Bellis  <bellis@lma.cnrs-mrs.fr>
#                   Renaud Ferrier <renaud.ferrier@emse.fr>
# Copyright (c) 2024 Cédric Bellis and Renaud Ferrier -- MIT License (see LICENSE)
# If you use SaltyFFTbox for your research, please cite:
#   C. Bellis and R. Ferrier, https://hal.science/hal-04211416v2/
# ------------------------------------------------------------------------------

# Interpolates a field on a set of points on an irregular grid.
# The idea is to morph the set of points and then interpolate on the equivalent regular grid
# This avoids having to implement and run a function for interpolation in adaptive grids,
# which would be probably much more costly than on regular grids

# @input
#  grid0     : the REGULAR grid that will be transformed by potential phi
#  phi       : the displacement potential on gridm (not contained in object gridm)
# bounds     : periodicity bounds structure.
#  ptsSet    : the set of points
#   X, Y     : coordinates of the points
#  field      : the field to interpolate
#  debugPlot : if true, plot the grid

import copy
import numpy as np
import matplotlib.pyplot as plt
from grad import grad
from pixelsInterpolation import pixelsInterpolation

def field_on_pts( grid0, phi, bounds, ptsSet, field, debugPlot ):

   ptsSetb = copy.copy(ptsSet)
   gphi = grad(phi,grid0)
   vxo = 0. # Matlab: zeros(size(ptsSetb)), i.e. a 1x1 zero (size of a structure)
   vyo = 0.

   omeg = .5 # relaxation parameter
   for i in range(100): # Fixed point to back-morph ptsSet. # FIXME: this is slow and does not work very well...
      vx = pixelsInterpolation( grid0, ptsSetb, gphi[:,:,:,0], bounds, True )
      vy = pixelsInterpolation( grid0, ptsSetb, gphi[:,:,:,1], bounds, True )
      ptsSetb.X = ptsSet.X - omeg*vx - (1-omeg)*vxo
      ptsSetb.Y = ptsSet.Y - omeg*vy - (1-omeg)*vyo
      vxo = vx; vyo = vy

   # Interpolate on the regular grid
   fieldI = pixelsInterpolation( grid0, ptsSetb, field, bounds, True )

   if debugPlot:
      plt.figure()
      plt.pcolormesh(grid0.X[:,:,0],grid0.Y[:,:,0],np.reshape(field,(grid0.N1,grid0.N2),order='F'),shading='auto'); plt.colorbar()
      plt.title('||j|| with mapping')
      plt.axis('equal')
      plt.plot(ptsSetb.X,ptsSetb.Y,color='white',linewidth=2)

      vx = pixelsInterpolation( grid0, ptsSetb, gphi[:,:,:,0], bounds, True )
      vy = pixelsInterpolation( grid0, ptsSetb, gphi[:,:,:,1], bounds, True )
      tx = ptsSetb.X + vx
      ty = ptsSetb.Y + vy
      gx = grid0.X + gphi[:,:,:,0]
      gy = grid0.Y + gphi[:,:,:,1]

      plt.figure()
      plt.pcolormesh(gx[:,:,0],gy[:,:,0],np.reshape(field,(grid0.N1,grid0.N2),order='F'),shading='auto'); plt.colorbar()
      plt.title('||j|| with mapping')
      plt.axis('equal')
      plt.plot(ptsSet.X,ptsSet.Y,color='black',linewidth=2)
      plt.plot(tx,ty,color='white',linewidth=2)

   return fieldI
