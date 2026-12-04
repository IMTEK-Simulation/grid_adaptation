# ------------------------------------------------------------------------------
# SaltyFFTbox -- Python translation of the original Matlab/Octave code
# Python translation generated with Claude (Anthropic AI assistant)
# Original authors: Cédric Bellis  <bellis@lma.cnrs-mrs.fr>
#                   Renaud Ferrier <renaud.ferrier@emse.fr>
# Copyright (c) 2024 Cédric Bellis and Renaud Ferrier -- MIT License (see LICENSE)
# If you use SaltyFFTbox for your research, please cite:
#   C. Bellis and R. Ferrier, https://hal.science/hal-04211416v2/
# ------------------------------------------------------------------------------

# Compute elastic strain from stress

import numpy as np

def elastic_defo(lamb,mu,sig):

   szsig = np.shape(sig); epse = np.zeros(szsig)

   nu = lamb/(2*(lamb+mu))          # Young and Poisson
   E  = mu*(3*lamb+2*mu)/(lamb+mu)

   upnsE = (1+nu)/E   # More practical coefficients
   nsE   = nu/E

   trsig = sig[:,:,:,0] + sig[:,:,:,1] + sig[:,:,:,2] # Trace of sigma

   epse[:,:,:,0] = upnsE * sig[:,:,:,0] - nsE * trsig  # Diagonal
   epse[:,:,:,1] = upnsE * sig[:,:,:,1] - nsE * trsig  # Diagonal
   epse[:,:,:,2] = upnsE * sig[:,:,:,2] - nsE * trsig  # Diagonal

   epse[:,:,:,3] = upnsE * sig[:,:,:,3]  # Non-diagonal terms
   epse[:,:,:,4] = upnsE * sig[:,:,:,4]  # Non-diagonal terms
   epse[:,:,:,5] = upnsE * sig[:,:,:,5]  # Non-diagonal terms

   return epse
