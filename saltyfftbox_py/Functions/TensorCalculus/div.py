# ------------------------------------------------------------------------------
# SaltyFFTbox -- Python translation of the original Matlab/Octave code
# Python translation generated with Claude (Anthropic AI assistant)
# Original authors: Cédric Bellis  <bellis@lma.cnrs-mrs.fr>
#                   Renaud Ferrier <renaud.ferrier@emse.fr>
# Copyright (c) 2024 Cédric Bellis and Renaud Ferrier -- MIT License (see LICENSE)
# If you use SaltyFFTbox for your research, please cite:
#   C. Bellis and R. Ferrier, https://hal.science/hal-04211416v2/
# ------------------------------------------------------------------------------

# Compute pixel-wise divergence operator (via Fourier)
# This can be for a vector, a symetric tensor in Voigt notation or a tensor 3x3

import numpy as np
from TF import TF
from ITF import ITF

def div(s,Grid):

   dim = np.shape(s)

   if len(dim)==4: # Pixel-wise vector (can be vector or Voigt symetric matrix)

      if (dim[3]==3): # conductivity case with s being a vector

         Fs1=TF(s[:,:,:,0]); Fs2=TF(s[:,:,:,1]); Fs3=TF(s[:,:,:,2])
         d = ITF(1j*( Grid.K1*Fs1 + Grid.K2*Fs2 + Grid.K3*Fs3 ))

      elif (dim[3]==6): # elasticity case with s being a symmetric second-order tensor in vector form

         d=np.zeros(tuple(dim[0:3])+(3,))
         Fs11=TF(s[:,:,:,0]); Fs22=TF(s[:,:,:,1]); Fs33=TF(s[:,:,:,2])
         Fs12=TF(s[:,:,:,3]); Fs13=TF(s[:,:,:,4]); Fs23=TF(s[:,:,:,5])
         d[:,:,:,0] = ITF(1j*(Grid.K1*Fs11+Grid.K2*Fs12+Grid.K3*Fs13))
         d[:,:,:,1] = ITF(1j*(Grid.K1*Fs12+Grid.K2*Fs22+Grid.K3*Fs23))
         d[:,:,:,2] = ITF(1j*(Grid.K1*Fs13+Grid.K2*Fs23+Grid.K3*Fs33))

   elif len(dim)==5: # elasticity case with s being a full second-order tensor

      d=np.zeros(tuple(dim[0:3])+(3,))

      Fs11=TF(s[:,:,:,0,0]); Fs12=TF(s[:,:,:,0,1]); Fs13=TF(s[:,:,:,0,2])
      Fs21=TF(s[:,:,:,1,0]); Fs22=TF(s[:,:,:,1,1]); Fs23=TF(s[:,:,:,1,2])
      Fs31=TF(s[:,:,:,2,0]); Fs32=TF(s[:,:,:,2,1]); Fs33=TF(s[:,:,:,2,2])

      d[:,:,:,0]=ITF(1j*(Grid.K1*Fs11+Grid.K2*Fs12+Grid.K3*Fs13))
      d[:,:,:,1]=ITF(1j*(Grid.K1*Fs21+Grid.K2*Fs22+Grid.K3*Fs23))
      d[:,:,:,2]=ITF(1j*(Grid.K1*Fs31+Grid.K2*Fs32+Grid.K3*Fs33))

   return d
