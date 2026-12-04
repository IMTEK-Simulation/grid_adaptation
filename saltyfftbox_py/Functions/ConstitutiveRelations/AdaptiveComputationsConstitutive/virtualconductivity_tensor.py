# ------------------------------------------------------------------------------
# SaltyFFTbox -- Python translation of the original Matlab/Octave code
# Python translation generated with Claude (Anthropic AI assistant)
# Original authors: Cédric Bellis  <bellis@lma.cnrs-mrs.fr>
#                   Renaud Ferrier <renaud.ferrier@emse.fr>
# Copyright (c) 2024 Cédric Bellis and Renaud Ferrier -- MIT License (see LICENSE)
# If you use SaltyFFTbox for your research, please cite:
#   C. Bellis and R. Ferrier, https://hal.science/hal-04211416v2/
# ------------------------------------------------------------------------------

# Compute virtual conductivity from k ISOTROPIC after mapping, and using J and F
# kv is anisotropic, i.e. matrix with component 11 22 12 (so only 2D here)

import numpy as np

def virtualconductivity_tensor(km,Grid):

   dim=np.shape(km)

   if len(dim)==2: # 2D -> add a third dimension of size 1
      kv = np.zeros(tuple(dim[0:2])+(1,3))
   else: # 3D
      kv = np.zeros(tuple(dim[0:3])+(3,))

   kv[:,:,:,0] = (1/Grid.J)*km*( Grid.F[:,:,:,1]**2 + Grid.F[:,:,:,2]**2 )
   kv[:,:,:,1] = (1/Grid.J)*km*( Grid.F[:,:,:,0]**2 + Grid.F[:,:,:,2]**2 )
   kv[:,:,:,2] = (1/Grid.J)*km*( -(Grid.F[:,:,:,0]+Grid.F[:,:,:,1])*Grid.F[:,:,:,2] )
   return kv
