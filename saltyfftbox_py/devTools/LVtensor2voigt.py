# ------------------------------------------------------------------------------
# SaltyFFTbox -- Python translation of the original Matlab/Octave code
# Python translation generated with Claude (Anthropic AI assistant)
# Original authors: Cédric Bellis  <bellis@lma.cnrs-mrs.fr>
#                   Renaud Ferrier <renaud.ferrier@emse.fr>
# Copyright (c) 2024 Cédric Bellis and Renaud Ferrier -- MIT License (see LICENSE)
# If you use SaltyFFTbox for your research, please cite:
#   C. Bellis and R. Ferrier, https://hal.science/hal-04211416v2/
# ------------------------------------------------------------------------------

# This function transforms a (stiffness-like) list of tensors into simili-Voigt notation
# 11, 22, 33, 12, 13, 23 (without 2 term anywhere)
# TODO: clean that function

import numpy as np

def LVtensor2voigt(HT):

 #  n = max(np.shape(HT)) # Normally its 3

 #  maxelem = np.max(HT)

   ntensors = np.shape(HT)[0]

   HV = np.zeros((ntensors,6,6))

#   # Tests on "Voigtisability"
#   shitty = False
#   for i in range(n):
#      for j in range(n):
#         for k in range(n):
#            for l in range(n):
#               if abs( HT[i,j,k,l] - HT[j,i,l,k] ) > 1e-12*maxelem:
#                  shitty = True
#
#   if shitty:
#      warnings.warn('Tensor seems not to have the required symmetry properties for Voigt formalism. Expect funky results.')

   # Get the index from coordinate (0-based)
   indexi = [0,1,2,0,0,1]
   indexj = [0,1,2,1,2,2]

   for p in range(6):
      i=indexi[p]; j=indexj[p]
      for q in range(6):
         k=indexi[q]; l=indexj[q]
         if q<=2:
            HV[:,p,q] = HT[:,i,j,k,l]
         else:
            HV[:,p,q] = HT[:,i,j,k,l] + HT[:,i,j,l,k] # For crossed terms, symmetry is taken into account

   return HV
