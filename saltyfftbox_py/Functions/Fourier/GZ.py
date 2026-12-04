# ------------------------------------------------------------------------------
# SaltyFFTbox -- Python translation of the original Matlab/Octave code
# Python translation generated with Claude (Anthropic AI assistant)
# Original authors: Cédric Bellis  <bellis@lma.cnrs-mrs.fr>
#                   Renaud Ferrier <renaud.ferrier@emse.fr>
# Copyright (c) 2024 Cédric Bellis and Renaud Ferrier -- MIT License (see LICENSE)
# If you use SaltyFFTbox for your research, please cite:
#   C. Bellis and R. Ferrier, https://hal.science/hal-04211416v2/
# ------------------------------------------------------------------------------

# Green operator Gamma_0 for anisotropic reference conductivity (mu011, mu022)
# (moved out of AdaptiveConductivity2DStrip.m so it also works in Octave)

import numpy as np

def GZ(tauy1,tauy2,K1,K2,mu011,mu022,Ind1_0,Ind2_0):
   Ftauy1=np.fft.fftshift(np.fft.fft2(tauy1,axes=(0,1)),axes=(0,1))
   Ftauy2=np.fft.fftshift(np.fft.fft2(tauy2,axes=(0,1)),axes=(0,1))

   Fgx=(((K1*Ftauy1+K2*Ftauy2)*K1)/(K1*mu011*K1+K2*mu022*K2))
   Fgy=(((K1*Ftauy1+K2*Ftauy2)*K2)/(K1*mu011*K1+K2*mu022*K2))

   Fgx[Ind1_0,Ind2_0]=0.
   Fgy[Ind1_0,Ind2_0]=0.

   gx=np.real(np.fft.ifft2(np.fft.ifftshift(Fgx,axes=(0,1)),axes=(0,1)))
   gy=np.real(np.fft.ifft2(np.fft.ifftshift(Fgy,axes=(0,1)),axes=(0,1)))
   return gx,gy
