# ------------------------------------------------------------------------------
# SaltyFFTbox -- Python translation of the original Matlab/Octave code
# Python translation generated with Claude (Anthropic AI assistant)
# Original authors: Cédric Bellis  <bellis@lma.cnrs-mrs.fr>
#                   Renaud Ferrier <renaud.ferrier@emse.fr>
# Copyright (c) 2024 Cédric Bellis and Renaud Ferrier -- MIT License (see LICENSE)
# If you use SaltyFFTbox for your research, please cite:
#   C. Bellis and R. Ferrier, https://hal.science/hal-04211416v2/
# ------------------------------------------------------------------------------

# Phase indicator evaluated from a (high-resolution) periodic pixel image
# at arbitrary points, e.g. the nodes of a regular or of a moved grid.
#
# @input
#  img      : n1 x n2 image, img(ix,iy) with ix along x and iy along y,
#             pixel (ix,iy) covers [(ix-1),ix]*H1/n1 x [(iy-1),iy]*H2/n2
#  X,Y      : coordinates of the evaluation points (any shape)
#  H1,H2    : size of the periodic cell
#  sampling : 'nearest'  -> value of the image pixel containing the point
#             'majority' -> majority vote of the image pixels covered by the
#                           grid cell attached to the point (the cell is the
#                           pixel [-h1/2,h1/2]x[-h2/2,h2/2] of the regular
#                           grid, mapped by the local gradient F of the grid
#                           transformation for a moved grid)
#  h1,h2    : (majority) pixel size of the computational grid
#  F        : (majority, optional) grid transformation gradient, Voigt
#             2D components F(:,:,:,1)=F11, F(:,:,:,2)=F22, F(:,:,:,3)=F12.
#             Empty or absent for a regular grid (F=identity).
#  nsub     : (majority) number of sub-samples per direction in each cell
#
# @output
#  Incl : indicator field (0/1), same shape as X
#  frac : volume fraction of phase 1 in each cell ('majority'), or Incl

import numpy as np

def ImageIncl( img, X, Y, H1, H2, sampling=None, h1=None, h2=None, F=None, nsub=None ):

   if sampling is None or np.size(sampling)==0: sampling = 'nearest'
   if F is None: F = []
   if nsub is None or np.size(nsub)==0: nsub = 16

   if sampling == 'nearest':
      Incl = lookup(img,X,Y,H1,H2)
      frac = Incl

   elif sampling == 'majority':
      if np.size(F)==0:
         F11 = np.ones(np.shape(X)); F22 = np.ones(np.shape(X)); F12 = np.zeros(np.shape(X))
      else:
         F11 = np.reshape(F[:,:,:,0],np.shape(X),order='F')
         F22 = np.reshape(F[:,:,:,1],np.shape(X),order='F')
         F12 = np.reshape(F[:,:,:,2],np.shape(X),order='F')
      s = (np.arange(1,nsub+1)-.5)/nsub - .5 # reference sub-sample offsets in [-1/2,1/2]
      frac = np.zeros(np.shape(X))
      for a in range(nsub):
         for b in range(nsub):
            dX = s[a]*h1; dY = s[b]*h2
            frac = frac + lookup(img, X + F11*dX + F12*dY, Y + F12*dX + F22*dY, H1, H2)
      frac = frac/nsub**2
      Incl = (frac>=.5).astype(float)

   else:
      raise ValueError('ImageIncl: unknown sampling %s' % sampling)

   return Incl,frac

# Periodic nearest-pixel lookup
def lookup( img, X, Y, H1, H2 ):
   n1,n2 = np.shape(img)
   ix = np.mod(np.floor(X/H1*n1),n1).astype(int) # 0-based indices
   iy = np.mod(np.floor(Y/H2*n2),n2).astype(int)
   v = img[ix,iy]
   return v
