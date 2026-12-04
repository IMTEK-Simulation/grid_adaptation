# ------------------------------------------------------------------------------
# SaltyFFTbox -- Python translation of the original Matlab/Octave code
# Python translation generated with Claude (Anthropic AI assistant)
# Original authors: Cédric Bellis  <bellis@lma.cnrs-mrs.fr>
#                   Renaud Ferrier <renaud.ferrier@emse.fr>
# Copyright (c) 2024 Cédric Bellis and Renaud Ferrier -- MIT License (see LICENSE)
# If you use SaltyFFTbox for your research, please cite:
#   C. Bellis and R. Ferrier, https://hal.science/hal-04211416v2/
# ------------------------------------------------------------------------------

# This function generates a 3D regular grid

# @inputs:
#  nx,ny,nz : nb of pixels along x, y and z
#  Lx,Ly,Lz : Length along x, y and z
#  offset   : from 0 to 1. Places the point wrt. the pixel 0->left, 1->right, .5->center

# @output:
#  grid : a grid structure

import numpy as np
from types import SimpleNamespace
from freq import freq

def generateGrid( nx, ny, nz, Lx, Ly, Lz, offsetx, offsety=None, offsetz=None ):

   # Offset is isotropic by default
   if offsety is None:
      offsety = offsetx
   if offsetz is None:
      offsetz = offsetx

   xlist = Lx/nx*(np.arange(nx)+offsetx)
   ylist = Ly/ny*(np.arange(ny)+offsety)
   zlist = Lz/nz*(np.arange(nz)+offsetz)

   X,Y,Z = np.meshgrid(xlist,ylist,zlist,indexing='ij') # Create the grid
   k1=freq(Lx/nx,nx); k2=freq(Ly/ny,ny); k3=freq(Lz/nz,nz) # Frequency grid.
   K1,K2,K3 = np.meshgrid(k1,k2,k3,indexing='ij')
   Ind1_0=np.where(k1==0)[0]; Ind2_0=np.where(k2==0)[0]; Ind3_0=np.where(k3==0)[0]

   # Store in grid structure
   grid = SimpleNamespace()
   grid.K1 = K1; grid.K2 = K2; grid.K3 = K3
   grid.Ind1_0 = Ind1_0; grid.Ind2_0 = Ind2_0; grid.Ind3_0 = Ind3_0
   grid.nelems = nx*ny*nz
   grid.N1 = nx; grid.N2 = ny; grid.N3 = nz
   grid.X = X; grid.Y = Y; grid.Z = Z
   grid.xmin = np.min(xlist); grid.xmax = np.max(xlist)
   grid.ymin = np.min(ylist); grid.ymax = np.max(ylist)
   grid.zmin = np.min(zlist); grid.zmax = np.max(zlist)

   return grid
