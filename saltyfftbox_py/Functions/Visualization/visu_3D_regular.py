# ------------------------------------------------------------------------------
# SaltyFFTbox -- Python translation of the original Matlab/Octave code
# Python translation generated with Claude (Anthropic AI assistant)
# Original authors: Cédric Bellis  <bellis@lma.cnrs-mrs.fr>
#                   Renaud Ferrier <renaud.ferrier@emse.fr>
# Copyright (c) 2024 Cédric Bellis and Renaud Ferrier -- MIT License (see LICENSE)
# If you use SaltyFFTbox for your research, please cite:
#   C. Bellis and R. Ferrier, https://hal.science/hal-04211416v2/
# ------------------------------------------------------------------------------

# Display a 3D field on a regular grid through slices

# @input
 # grid       : grid structure
 # bounds     : periodicity bounds structure.
 # field      : scalar field to display
 # slices     : array: position of the slices (one line per slice: [axis (1,2 or 3), offset])
 # hardInterp : if true, there is no interpolation (just closest point). Its useful for boolean values for example

# @output
 # h : graphic handle.

# Rem: the current matplotlib axes must be a 3D axes (projection='3d'). The colormap is the current default one (set it with plt.set_cmap, as Matlab colormap)

import numpy as np
import matplotlib.pyplot as plt
from matplotlib import colors
from generateGrid import generateGrid
from voxelsInterpolation import voxelsInterpolation

def visu_3D_regular( grid, bounds, field, slices, hardInterp ):

   slices = np.atleast_2d(slices)
   nslice = np.shape(slices)[0]
   ax3 = plt.gca()
   norm = colors.Normalize(vmin=np.min(field),vmax=np.max(field)) # Color scaling (Matlab: axis CLim)

   dx = bounds.xmax - bounds.xmin; dx = dx*(grid.N1+1)/grid.N1 # Hacky Warning: Bigger grid for display reasons
   dy = bounds.ymax - bounds.ymin; dy = dy*(grid.N2+1)/grid.N2 # Add 1 pixel
   dz = bounds.zmax - bounds.zmin; dz = dz*(grid.N3+1)/grid.N3 #

   for i in range(nslice):
      axis   = int(slices[i,0])
      offset = slices[i,1]

      n1n2n3       = [grid.N1+1,grid.N2+1,grid.N3+1]
      offset = offset * (n1n2n3[axis-1]-1)/(n1n2n3[axis-1]) # Reverse the hacky transformation of dx, dy and dz.
      n1n2n3[axis-1] = 1 # Only one voxel in the plane orthogonal direction

      off123      = [0,0,0]
      off123[axis-1] = offset

      grid0   = generateGrid( n1n2n3[0], n1n2n3[1], n1n2n3[2], dx, dy, dz, off123[0], off123[1], off123[2] ) # Create the plane's grid
      field0  = voxelsInterpolation( grid, grid0, field, bounds, False, hardInterp ) # interpolate on the plane

      # Now we need to permutate the axis of X, Y and Z to transform them into matrices.
      lst = [a for a in [0,1,2] if a != axis-1]; lst = lst+[axis-1]
      X = np.transpose(grid0.X,lst)[:,:,0]; Y = np.transpose(grid0.Y,lst)[:,:,0]; Z = np.transpose(grid0.Z,lst)[:,:,0]
      field0 = np.transpose(field0,lst)[:,:,0]

      h = ax3.plot_surface(X,Y,Z,facecolors=plt.get_cmap()(norm(field0)),shade=False)

   return h
