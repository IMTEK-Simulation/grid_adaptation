# ------------------------------------------------------------------------------
# SaltyFFTbox -- Python translation of the original Matlab/Octave code
# Python translation generated with Claude (Anthropic AI assistant)
# Original authors: Cédric Bellis  <bellis@lma.cnrs-mrs.fr>
#                   Renaud Ferrier <renaud.ferrier@emse.fr>
# Copyright (c) 2024 Cédric Bellis and Renaud Ferrier -- MIT License (see LICENSE)
# If you use SaltyFFTbox for your research, please cite:
#   C. Bellis and R. Ferrier, https://hal.science/hal-04211416v2/
# ------------------------------------------------------------------------------

# C0 weighted scalar product

import numpy as np
from types import SimpleNamespace
from conductivity import conductivity
from elasticity import elasticity

def spC0(l0,m0,e1,e2):

   N1=np.shape(e1)[0]; N2=np.shape(e1)[1]; N3=np.shape(e1)[2]

   if np.shape(e1)[3]==3: # Conductivity case
      # Build conductivity structure. TODO: that structure should rather be the argument of the function
      const_law = SimpleNamespace()
      const_law.k = m0

      C0e1 = conductivity(const_law,e1)
      sp = np.sum(C0e1[:,:,:,0]*e2[:,:,:,0]+C0e1[:,:,:,1]*e2[:,:,:,1]+C0e1[:,:,:,2]*e2[:,:,:,2])/(N1*N2*N3)

   elif np.shape(e1)[3]==6: # Elasticity case
      # Build elasticity structure. TODO: that structure should rather be the argument of the function
      const_law = SimpleNamespace()
      const_law.lambda_ = l0; const_law.mu = m0

      C0e1 = elasticity(const_law,e1)
      sp = np.sum(C0e1[:,:,:,0]*e2[:,:,:,0]+C0e1[:,:,:,1]*e2[:,:,:,1]+C0e1[:,:,:,2]*e2[:,:,:,2]+
                  C0e1[:,:,:,3]*e2[:,:,:,3]+C0e1[:,:,:,4]*e2[:,:,:,4]+C0e1[:,:,:,5]*e2[:,:,:,5])/(N1*N2*N3)

   return sp
