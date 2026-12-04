# ------------------------------------------------------------------------------
# SaltyFFTbox -- Python translation of the original Matlab/Octave code
# Python translation generated with Claude (Anthropic AI assistant)
# Original authors: Cédric Bellis  <bellis@lma.cnrs-mrs.fr>
#                   Renaud Ferrier <renaud.ferrier@emse.fr>
# Copyright (c) 2024 Cédric Bellis and Renaud Ferrier -- MIT License (see LICENSE)
# If you use SaltyFFTbox for your research, please cite:
#   C. Bellis and R. Ferrier, https://hal.science/hal-04211416v2/
# ------------------------------------------------------------------------------

# Compute effective properties
# This has to be called after the equilibrium has been met.
# This computes the macroscale homogeneous conductivity for which the energy is the one obtained at microscale
# Computation through stress is also performed for completness (but its less accurate)

import numpy as np
from conductivity import conductivity

def PropEff(eps,Eps,const_law):

   sig = conductivity(const_law,eps)

   # Energy-based definition
   Weff = np.sum(eps[:,:,:,0]*sig[:,:,:,0] + eps[:,:,:,1]*sig[:,:,:,1] + eps[:,:,:,2]*sig[:,:,:,2])

   keffW = Weff/np.sum(Eps[:,:,:,0]*Eps[:,:,:,0])

   # stress field-based definition
   keffsig = np.sum(sig[:,:,:,0])/np.sum(Eps[:,:,:,0])
   return keffW,keffsig
