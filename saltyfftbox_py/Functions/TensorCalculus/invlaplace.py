# ------------------------------------------------------------------------------
# SaltyFFTbox -- Python translation of the original Matlab/Octave code
# Python translation generated with Claude (Anthropic AI assistant)
# Original authors: Cédric Bellis  <bellis@lma.cnrs-mrs.fr>
#                   Renaud Ferrier <renaud.ferrier@emse.fr>
# Copyright (c) 2024 Cédric Bellis and Renaud Ferrier -- MIT License (see LICENSE)
# If you use SaltyFFTbox for your research, please cite:
#   C. Bellis and R. Ferrier, https://hal.science/hal-04211416v2/
# ------------------------------------------------------------------------------

# Inverse of Laplacian (or inverse of divgrad)

import numpy as np
from TF import TF
from ITF import ITF
from TF_mult import TF_mult
from ITF_mult import ITF_mult

def invlaplace(h,Grid):

   dim = np.shape(h)
   if len(dim)==2: h = np.reshape(h,tuple(dim)+(1,)) # (Matlab: a N1xN2 array is also N1xN2x1)
   NormK2 = Grid.K1*Grid.K1+Grid.K2*Grid.K2+Grid.K3*Grid.K3 # NormK.^2 (save a sqrt)

   if (len(dim)==2)or(len(dim)==3): # h is a scalar field
      Fh = TF(h)

      Fl = Fh/(-NormK2)
      Fl[Grid.Ind1_0,Grid.Ind2_0,Grid.Ind3_0] = 0.

      l = ITF(Fl)

   else: # h is a vector field
      Fh = TF_mult(h)

      Fl = np.zeros(np.shape(Fh),dtype=complex)
      for i in range(3):
         Fl[:,:,:,i] = Fh[:,:,:,i]/(-NormK2)
         Fl[Grid.Ind1_0,Grid.Ind2_0,Grid.Ind3_0,i] = 0.

      l = ITF_mult(Fl)

   return l
