# ------------------------------------------------------------------------------
# SaltyFFTbox -- Python translation of the original Matlab/Octave code
# Python translation generated with Claude (Anthropic AI assistant)
# Original authors: Cédric Bellis  <bellis@lma.cnrs-mrs.fr>
#                   Renaud Ferrier <renaud.ferrier@emse.fr>
# Copyright (c) 2024 Cédric Bellis and Renaud Ferrier -- MIT License (see LICENSE)
# If you use SaltyFFTbox for your research, please cite:
#   C. Bellis and R. Ferrier, https://hal.science/hal-04211416v2/
# ------------------------------------------------------------------------------

# Compute deviatoric component

import numpy as np
from trace import trace

def dev(c):

   cd = np.zeros(np.shape(c))
   Tr = trace(c)

   if len(np.shape(cd))==4: # c is a symmetric matrix in Voigt form (6)
      cd[:,:,:,0] = c[:,:,:,0]-Tr/3
      cd[:,:,:,1] = c[:,:,:,1]-Tr/3
      cd[:,:,:,2] = c[:,:,:,2]-Tr/3
      cd[:,:,:,3] = c[:,:,:,3]
      cd[:,:,:,4] = c[:,:,:,4]
      cd[:,:,:,5] = c[:,:,:,5]
   elif len(np.shape(cd))==5: # c is non symmetric, in matrix form (3x3)
      cd[:,:,:,0,0] = c[:,:,:,0,0] - Tr/3
      cd[:,:,:,0,1] = c[:,:,:,0,1]
      cd[:,:,:,0,2] = c[:,:,:,0,2]
      cd[:,:,:,1,0] = c[:,:,:,1,0]
      cd[:,:,:,1,1] = c[:,:,:,1,1] - Tr/3
      cd[:,:,:,1,2] = c[:,:,:,1,2]
      cd[:,:,:,2,0] = c[:,:,:,2,0]
      cd[:,:,:,2,1] = c[:,:,:,2,1]
      cd[:,:,:,2,2] = c[:,:,:,2,2] - Tr/3

   return cd
