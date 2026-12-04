# ------------------------------------------------------------------------------
# SaltyFFTbox -- Python translation of the original Matlab/Octave code
# Python translation generated with Claude (Anthropic AI assistant)
# Original authors: Cédric Bellis  <bellis@lma.cnrs-mrs.fr>
#                   Renaud Ferrier <renaud.ferrier@emse.fr>
# Copyright (c) 2024 Cédric Bellis and Renaud Ferrier -- MIT License (see LICENSE)
# If you use SaltyFFTbox for your research, please cite:
#   C. Bellis and R. Ferrier, https://hal.science/hal-04211416v2/
# ------------------------------------------------------------------------------

# Homogenized tensor from the solutions of the cell problems for the loadings E_j=e_j
#  energy-based : A(i,j) = < e^(i) . s^(j) >      (invariant under the mapping)
#  flux-based   : A(i,j) = < q^(j)_i >  with q = F.s/J on the adapted grid,
#                 i.e. < F.s^(j) >_C since the C-average already carries J
# Rem: eps and sig are lists (Matlab cell arrays) of fields

import numpy as np

def homogenizedTensor( eps, sig, F, nload ):
   AW=np.zeros((nload,nload)); Asig=np.zeros((nload,nload))
   nel=np.size(eps[0][:,:,:,0])
   for j in range(nload):
      if np.size(F)==0: # isempty(F)
         q1=sig[j][:,:,:,0]; q2=sig[j][:,:,:,1]
      else:
         q1=F[:,:,:,0]*sig[j][:,:,:,0]+F[:,:,:,2]*sig[j][:,:,:,1]
         q2=F[:,:,:,2]*sig[j][:,:,:,0]+F[:,:,:,1]*sig[j][:,:,:,1]
      Asig[0,j]=np.sum(q1)/nel; Asig[1,j]=np.sum(q2)/nel
      for i in range(nload):
         AW[i,j]=np.sum(eps[i][:,:,:,0]*sig[j][:,:,:,0]+eps[i][:,:,:,1]*sig[j][:,:,:,1])/nel
   return AW,Asig
