# ------------------------------------------------------------------------------
# SaltyFFTbox -- Python translation of the original Matlab/Octave code
# Python translation generated with Claude (Anthropic AI assistant)
# Original authors: Cédric Bellis  <bellis@lma.cnrs-mrs.fr>
#                   Renaud Ferrier <renaud.ferrier@emse.fr>
# Copyright (c) 2024 Cédric Bellis and Renaud Ferrier -- MIT License (see LICENSE)
# If you use SaltyFFTbox for your research, please cite:
#   C. Bellis and R. Ferrier, https://hal.science/hal-04211416v2/
# ------------------------------------------------------------------------------

# Display a 3D field on an adaptive grid through slices

# /!\ Hacky A.F. /!\ I create a regular 2D grid, which I deform according to phi, and on which I display the fields
# FIXME: Looking for any better way to display the morphed grid.

# @input
 # grid       : REGULAR grid structure
 # phi        : deformation potential
 # bounds     : periodicity bounds structure.
 # field      : scalar field to display
 # slices     : array: position of the slices (one line per slice: [axis (1,2 or 3), offset])
 # linesFreq  : Pixels limits drawing frequency. If false, do not draw pixels limits
 # hardInterp : if true, there is no interpolation (just closest point). Its useful for boolean values for example

# @output
 # h : graphic handle.

# Rem: the current matplotlib axes must be a 3D axes (projection='3d'). The colormap is the current default one (set it with plt.set_cmap, as Matlab colormap)

import copy
import numpy as np
import matplotlib.pyplot as plt
from matplotlib import colors
from generateGrid import generateGrid
from grad import grad
from voxelsInterpolation import voxelsInterpolation

def visu_3D_adaptive( grid, phi, bounds, field, slices, linesFreq, hardInterp ):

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

      grid0 = generateGrid( n1n2n3[0], n1n2n3[1], n1n2n3[2], dx, dy, dz, off123[0], off123[1], off123[2] ) # Create the plane's grid
      gridD = copy.copy(grid0) # Will be adapted manually

      # Morph the grid
      gphi = grad(phi,grid)
      gphix  = voxelsInterpolation( grid, grid0, gphi[:,:,:,0], bounds, False, hardInterp )
      gphiy  = voxelsInterpolation( grid, grid0, gphi[:,:,:,1], bounds, False, hardInterp )
      gphiz  = voxelsInterpolation( grid, grid0, gphi[:,:,:,2], bounds, False, hardInterp )
      gridD.X = gridD.X+gphix; gridD.Y = gridD.Y+gphiy; gridD.Z = gridD.Z+gphiz

      field0 = voxelsInterpolation( grid, grid0, field, bounds, False, hardInterp ) # interpolate on the plane ON THE REGULAR GRID

      # Now we need to permutate the axis of X, Y and Z to transform them into matrices.
      lst = [a for a in [0,1,2] if a != axis-1]; lst = lst+[axis-1]
      X = np.transpose(gridD.X,lst)[:,:,0]; Y = np.transpose(gridD.Y,lst)[:,:,0]; Z = np.transpose(gridD.Z,lst)[:,:,0]
      field0 = np.transpose(field0,lst)[:,:,0]

      h = ax3.plot_surface(X,Y,Z,facecolors=plt.get_cmap()(norm(field0)),shade=False)

      # Test if we want to display the pixels limits
      if (not isinstance(linesFreq,bool)) and linesFreq == 0: # linesFreq == false
         continue
      elif isinstance(linesFreq,bool): # Means it is 'true' => put frequency to 1
         if linesFreq == False:
            continue
         linesFreq = 1
      else:

         # Compute display frequency
         l1 = list(range(1,n1n2n3[lst[0]]+1,linesFreq)); l2 = list(range(1,n1n2n3[lst[1]]+1,linesFreq))
         if l1[-1] != n1n2n3[lst[0]]: l1 = l1+[n1n2n3[lst[0]]] # Add last value if needed
         if l2[-1] != n1n2n3[lst[1]]: l2 = l2+[n1n2n3[lst[1]]] # Add last value if needed
         l1 = np.array(l1)-1; l2 = np.array(l2)-1 # 0-based

         # Compute reduced grid: only some of the grid points, to make it actually readable
         xred = X[np.ix_(l1,l2)]; yred = Y[np.ix_(l1,l2)]; zred = Z[np.ix_(l1,l2)]

         for c in range(np.shape(xred)[1]): # line(xred,yred,zred): one line per column
            ax3.plot(xred[:,c],yred[:,c],zred[:,c],color='#4DBEEE',linewidth=1.5)
         for c in range(np.shape(xred)[0]): # line(xred',yred',zred')
            ax3.plot(xred[c,:],yred[c,:],zred[c,:],color='#D95319',linewidth=1.5)

   return h
