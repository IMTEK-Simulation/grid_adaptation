# ------------------------------------------------------------------------------
# SaltyFFTbox -- Python translation of the original Matlab/Octave code
# Python translation generated with Claude (Anthropic AI assistant)
# Original authors: Cédric Bellis  <bellis@lma.cnrs-mrs.fr>
#                   Renaud Ferrier <renaud.ferrier@emse.fr>
# Copyright (c) 2024 Cédric Bellis and Renaud Ferrier -- MIT License (see LICENSE)
# If you use SaltyFFTbox for your research, please cite:
#   C. Bellis and R. Ferrier, https://hal.science/hal-04211416v2/
# ------------------------------------------------------------------------------

# This function blurs a field.
# This should be equivalent to matlab's imgaussfilt, except that we are sure of what exactly is inside

import numpy as np
from freq import freq
from TF import TF
from ITF import ITF

def fourierBlur( M, alpha, mask=None ):
   # M     : Initial map
   # alpha : blur factor (window size in pixels). TODO: decide if its better to use "physical" size instead.
   # mask  : optional mask

   # Handle the no-blur case.
   if alpha == 0:
      Mblur = M
      return Mblur

   # Create frequencies
   if len(np.shape(M))==2:
      N1,N2 = np.shape(M)
      k1=freq(1,N1); k2=freq(1,N2) # Frequency grid
      K1,K2 = np.meshgrid(k1,k2,indexing='ij')
      Xi2 = K1**2 + K2**2
   else:
      N1,N2,N3 = np.shape(M)
      k1=freq(1,N1); k2=freq(1,N2); k3=freq(1,N3) # Frequency grid
      K1,K2,K3 = np.meshgrid(k1,k2,k3,indexing='ij')
      Xi2 = K1**2 + K2**2 + K3**2

   kernel = np.exp( -alpha**2*Xi2/2 )

   if mask is not None:
      FMa  = TF(mask)
      FMaB = kernel * FMa
      normal = ITF(FMaB) # Normalization factor
      maxc = np.max(normal)
      normal[normal<1e-6*maxc] = maxc  # Values that are too small (or negative) are put to max (because of the division).

      FM = TF(M*mask)
      FMB = kernel * FM
      outputI = ITF(FMB)

      output2 = outputI/normal
      Mblur   = output2*mask # output outside the mask is zero

   else: # No mask. Just pass to Fourier and apply filter. And back to real space
      FM = TF(M)
      FMB = kernel * FM
      Mblur = ITF(FMB)

   return Mblur
