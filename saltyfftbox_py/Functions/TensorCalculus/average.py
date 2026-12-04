# ------------------------------------------------------------------------------
# SaltyFFTbox -- Python translation of the original Matlab/Octave code
# Python translation generated with Claude (Anthropic AI assistant)
# Original authors: Cédric Bellis  <bellis@lma.cnrs-mrs.fr>
#                   Renaud Ferrier <renaud.ferrier@emse.fr>
# Copyright (c) 2024 Cédric Bellis and Renaud Ferrier -- MIT License (see LICENSE)
# If you use SaltyFFTbox for your research, please cite:
#   C. Bellis and R. Ferrier, https://hal.science/hal-04211416v2/
# ------------------------------------------------------------------------------

# Compute average of field (condensed array)

import numpy as np

def average(e):

   dim = np.shape(e)

   if len(dim)==4: # e is a symmetric tensor in vector form of length 6 locally

      emoy = np.zeros((1,dim[3]))
      for j in range(dim[3]):
         emoy[0,j] = np.sum(e[:,:,:,j]) / (dim[0]*dim[1]*dim[2])

   elif len(dim)==5: # e is a 3x3 tensor locally

      emoy = np.zeros((3,3))
      for i in range(3):
         for j in range(3):
            emoy[i,j] = np.sum(e[:,:,:,i,j]) / (dim[0]*dim[1]*dim[2])

   return emoy
