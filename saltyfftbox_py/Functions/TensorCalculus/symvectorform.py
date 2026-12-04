# ------------------------------------------------------------------------------
# SaltyFFTbox -- Python translation of the original Matlab/Octave code
# Python translation generated with Claude (Anthropic AI assistant)
# Original authors: Cédric Bellis  <bellis@lma.cnrs-mrs.fr>
#                   Renaud Ferrier <renaud.ferrier@emse.fr>
# Copyright (c) 2024 Cédric Bellis and Renaud Ferrier -- MIT License (see LICENSE)
# If you use SaltyFFTbox for your research, please cite:
#   C. Bellis and R. Ferrier, https://hal.science/hal-04211416v2/
# ------------------------------------------------------------------------------

# Symmetrization of a second-order tensor (typically a gradient field)
# Convert symmetric part of tensor form of size 3x3 locally to vector of length 6 locally

import numpy as np

def symvectorform(tens):

   # tens is a 3x3 tensor locally
   dim = np.shape(tens)

   # Tensor symmetric component notation : 11 22 33 12 13 23
   tenssym = np.zeros(tuple(dim[0:3])+(6,))

   tenssym[:,:,:,0] = tens[:,:,:,0,0]
   tenssym[:,:,:,1] = tens[:,:,:,1,1]
   tenssym[:,:,:,2] = tens[:,:,:,2,2]

   tenssym[:,:,:,3] = (tens[:,:,:,0,1]+tens[:,:,:,1,0])/2
   tenssym[:,:,:,4] = (tens[:,:,:,0,2]+tens[:,:,:,2,0])/2
   tenssym[:,:,:,5] = (tens[:,:,:,1,2]+tens[:,:,:,2,1])/2

   return tenssym
