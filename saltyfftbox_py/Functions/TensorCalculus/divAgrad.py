# ------------------------------------------------------------------------------
# SaltyFFTbox -- Python translation of the original Matlab/Octave code
# Python translation generated with Claude (Anthropic AI assistant)
# Original authors: Cédric Bellis  <bellis@lma.cnrs-mrs.fr>
#                   Renaud Ferrier <renaud.ferrier@emse.fr>
# Copyright (c) 2024 Cédric Bellis and Renaud Ferrier -- MIT License (see LICENSE)
# If you use SaltyFFTbox for your research, please cite:
#   C. Bellis and R. Ferrier, https://hal.science/hal-04211416v2/
# ------------------------------------------------------------------------------

# Compute div(A.grad(p)) with p scalar field
# A is a pixel-wise symetric 2x2 tensor in Voigt form (ie a vector of size 3)

import numpy as np
from grad import grad
from div import div

def divAgrad(p,A,Grid):

   dim = np.shape(p)
   gp = grad(p,Grid)

   if len(dim)==2: # 2D
      Agradp = np.zeros(tuple(dim[0:2])+(1,3))
   else: # 3D
      Agradp = np.zeros(tuple(dim[0:3])+(3,))

   Agradp[:,:,:,0] = A[:,:,:,0]*gp[:,:,:,0] + A[:,:,:,2]*gp[:,:,:,1]
   Agradp[:,:,:,1] = A[:,:,:,2]*gp[:,:,:,0] + A[:,:,:,1]*gp[:,:,:,1]
   s = div(Agradp,Grid)
   return s
