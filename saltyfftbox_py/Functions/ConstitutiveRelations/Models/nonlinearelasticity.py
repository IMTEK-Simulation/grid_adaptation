# ------------------------------------------------------------------------------
# SaltyFFTbox -- Python translation of the original Matlab/Octave code
# Python translation generated with Claude (Anthropic AI assistant)
# Original authors: Cédric Bellis  <bellis@lma.cnrs-mrs.fr>
#                   Renaud Ferrier <renaud.ferrier@emse.fr>
# Copyright (c) 2024 Cédric Bellis and Renaud Ferrier -- MIT License (see LICENSE)
# If you use SaltyFFTbox for your research, please cite:
#   C. Bellis and R. Ferrier, https://hal.science/hal-04211416v2/
# ------------------------------------------------------------------------------

# Compute non-linear elastic behavior: perfect plasticity
# (non incremental, infinitesimal strain-based model)

import numpy as np
from trace import trace
from dev import dev

def nonlinearelasticity(l,m,y,eps):

   sig = np.zeros(np.shape(eps))

   # Bulk modulus kappa
   k = l+2*m/3

   # Equivalent strain
   epsd = dev(eps)
   epseq = np.sqrt((2/3)*( epsd[:,:,:,0]**2+epsd[:,:,:,1]**2+epsd[:,:,:,2]**2+2*(epsd[:,:,:,3]**2+epsd[:,:,:,4]**2+epsd[:,:,:,5]**2) ))

   # Strain dependent shear modulus
   ind = (epseq<(y/(3*m)))
   mp = m*ind + (y/(3*epseq))*(1-ind)

   kTr = k*trace(eps)
   sig[:,:,:,0] = kTr + 2*mp*epsd[:,:,:,0]
   sig[:,:,:,1] = kTr + 2*mp*epsd[:,:,:,1]
   sig[:,:,:,2] = kTr + 2*mp*epsd[:,:,:,2]
   sig[:,:,:,3] = 2*mp*epsd[:,:,:,3]
   sig[:,:,:,4] = 2*mp*epsd[:,:,:,4]
   sig[:,:,:,5] = 2*mp*epsd[:,:,:,5]
   return sig
