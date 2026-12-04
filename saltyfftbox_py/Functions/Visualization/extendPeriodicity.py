# ------------------------------------------------------------------------------
# SaltyFFTbox -- Python translation of the original Matlab/Octave code
# Python translation generated with Claude (Anthropic AI assistant)
# Original authors: Cédric Bellis  <bellis@lma.cnrs-mrs.fr>
#                   Renaud Ferrier <renaud.ferrier@emse.fr>
# Copyright (c) 2024 Cédric Bellis and Renaud Ferrier -- MIT License (see LICENSE)
# If you use SaltyFFTbox for your research, please cite:
#   C. Bellis and R. Ferrier, https://hal.science/hal-04211416v2/
# ------------------------------------------------------------------------------

# Extends a 3D field by periodicity

import numpy as np

def extendPeriodicity( X ):

   shape = np.shape(X)
   N1 = shape[0]; N2 = shape[1]; N3 = shape[2]

   # Bulk
   Xe = np.zeros((N1+2,N2+2,N3+2)); Xe[1:-1,1:-1,1:-1] = X

   # Faces
   Xe[0,1:-1,1:-1] = X[-1,:,:]; Xe[-1,1:-1,1:-1] = X[0,:,:]
   Xe[1:-1,0,1:-1] = X[:,-1,:]; Xe[1:-1,-1,1:-1] = X[:,0,:]
   Xe[1:-1,1:-1,0] = X[:,:,-1]; Xe[1:-1,1:-1,-1] = X[:,:,0]

   # Edges
   Xe[0,0,1:-1] = X[-1,-1,:]; Xe[0,-1,1:-1] = X[-1,0,:]; Xe[-1,0,1:-1] = X[0,-1,:]; Xe[-1,-1,1:-1] = X[0,0,:]
   Xe[0,1:-1,0] = X[-1,:,-1]; Xe[0,1:-1,-1] = X[-1,:,0]; Xe[-1,1:-1,0] = X[0,:,-1]; Xe[-1,1:-1,-1] = X[0,:,0]
   Xe[1:-1,0,0] = X[:,-1,-1]; Xe[1:-1,0,-1] = X[:,-1,0]; Xe[1:-1,-1,0] = X[:,0,-1]; Xe[1:-1,-1,-1] = X[:,0,0]

   # Corners
   Xe[0,0,0] = X[-1,-1,-1]; Xe[-1,0,0] = X[0,-1,-1]; Xe[0,-1,0] = X[-1,0,-1]; Xe[0,0,-1] = X[-1,-1,0]
   Xe[-1,-1,0] = X[0,0,-1]; Xe[-1,0,-1] = X[0,-1,0]; Xe[0,-1,-1] = X[-1,0,0]; Xe[-1,-1,-1] = X[0,0,0]

   return Xe
