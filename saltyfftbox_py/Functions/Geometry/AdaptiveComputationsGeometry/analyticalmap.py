# ------------------------------------------------------------------------------
# SaltyFFTbox -- Python translation of the original Matlab/Octave code
# Python translation generated with Claude (Anthropic AI assistant)
# Original authors: Cédric Bellis  <bellis@lma.cnrs-mrs.fr>
#                   Renaud Ferrier <renaud.ferrier@emse.fr>
# Copyright (c) 2024 Cédric Bellis and Renaud Ferrier -- MIT License (see LICENSE)
# If you use SaltyFFTbox for your research, please cite:
#   C. Bellis and R. Ferrier, https://hal.science/hal-04211416v2/
# ------------------------------------------------------------------------------

# Move a grid according to an analytical atanh map (see the equation above)
# Only coordinate x is impacted

import numpy as np

def analyticalmap(X,Y,A,L):

   Xc=0.5; Yc=0.5 # Genter of the grid (that won't be moved)

   # Non-uniform stretching
   x=A*np.arctanh(L*(X-Xc))
   # x=A*np.tan(L*(X-Xc))
   # x=A*np.sinh(L*(X-Xc))

   # Y-coordinate is conserved
   y=Y-Yc

   # Analytical gradient of the map
   dim=np.shape(X)

   if len(dim)==2:
      F = np.zeros(tuple(dim[0:2])+(1,3))
   else:
      F = np.zeros(tuple(dim[0:3])+(3,))

   # Non-uniform stretchin
   F[:,:,:,0] = np.reshape(A*L/(1-(L*(X-Xc))**2),np.shape(F[:,:,:,0])) # atanh
   # F[:,:,:,0] = A*L/(np.cos(L*(X-Xc))**2) #tan
   # F[:,:,:,0] = A*L*np.cosh(L*(X-Xc)) #sinh

   F[:,:,:,1] = 1.

   # Analytical Jacobian
   J = F[:,:,:,0]*F[:,:,:,1]
   return x,y,F,J
