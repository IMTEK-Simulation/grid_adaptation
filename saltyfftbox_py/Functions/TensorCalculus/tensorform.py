# ------------------------------------------------------------------------------
# SaltyFFTbox -- Python translation of the original Matlab/Octave code
# Python translation generated with Claude (Anthropic AI assistant)
# Original authors: Cédric Bellis  <bellis@lma.cnrs-mrs.fr>
#                   Renaud Ferrier <renaud.ferrier@emse.fr>
# Copyright (c) 2024 Cédric Bellis and Renaud Ferrier -- MIT License (see LICENSE)
# If you use SaltyFFTbox for your research, please cite:
#   C. Bellis and R. Ferrier, https://hal.science/hal-04211416v2/
# ------------------------------------------------------------------------------

# Convert vector of length 6 locally to symmetric tensor form of size 3x3
# locally

import numpy as np

def tensorform(tensvect):
   # Tensor symmetric component notation : 11 22 33 12 13 23
   dim=np.shape(tensvect)

   # tens is necessarily symmetric
   # tens=[11 12 13 ; 21 22 23 ; 31 32 33 ]
   tens=np.zeros(tuple(dim[0:3])+(3,3))

   tens[:,:,:,0,0] = tensvect[:,:,:,0]
   tens[:,:,:,0,1] = tensvect[:,:,:,3]
   tens[:,:,:,0,2] = tensvect[:,:,:,4]

   tens[:,:,:,1,0] = tensvect[:,:,:,3]
   tens[:,:,:,1,1] = tensvect[:,:,:,1]
   tens[:,:,:,1,2] = tensvect[:,:,:,5]

   tens[:,:,:,2,0] = tensvect[:,:,:,4]
   tens[:,:,:,2,1] = tensvect[:,:,:,5]
   tens[:,:,:,2,2] = tensvect[:,:,:,2]
   return tens
