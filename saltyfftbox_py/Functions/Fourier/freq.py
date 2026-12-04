# ------------------------------------------------------------------------------
# SaltyFFTbox -- Python translation of the original Matlab/Octave code
# Python translation generated with Claude (Anthropic AI assistant)
# Original authors: Cédric Bellis  <bellis@lma.cnrs-mrs.fr>
#                   Renaud Ferrier <renaud.ferrier@emse.fr>
# Copyright (c) 2024 Cédric Bellis and Renaud Ferrier -- MIT License (see LICENSE)
# If you use SaltyFFTbox for your research, please cite:
#   C. Bellis and R. Ferrier, https://hal.science/hal-04211416v2/
# ------------------------------------------------------------------------------

# Function to compute the Fourier number (frequencies or wave number to be
# checked)

import numpy as np

def freq(delta,N):

   k1 = np.mod( 1/2 + np.arange(N)/N , 1 ) - 1/2
   k1 = k1/delta
   k=np.zeros(np.shape(k1))
   flkd2 = int(np.floor(len(k)/2))

   # Rem: in the Matlab version, flipud is applied to row vectors, which has no effect
   if np.mod(N,2) == 1: # Odd number
      k[0:flkd2] = k1[flkd2+1:len(k1)]
      k[flkd2:len(k)] = k1[0:flkd2+1]
   else: # Even number
      k[0:flkd2] = k1[flkd2:len(k1)]
      k[flkd2:len(k)] = k1[0:flkd2]

   k=2*np.pi*k
   return k
