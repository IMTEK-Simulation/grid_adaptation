# ------------------------------------------------------------------------------
# SaltyFFTbox -- Python translation of the original Matlab/Octave code
# Python translation generated with Claude (Anthropic AI assistant)
# Original authors: Cédric Bellis  <bellis@lma.cnrs-mrs.fr>
#                   Renaud Ferrier <renaud.ferrier@emse.fr>
# Copyright (c) 2024 Cédric Bellis and Renaud Ferrier -- MIT License (see LICENSE)
# If you use SaltyFFTbox for your research, please cite:
#   C. Bellis and R. Ferrier, https://hal.science/hal-04211416v2/
# ------------------------------------------------------------------------------

# Compute u solution of div(C0.grad(u))=v

import numpy as np
from TF import TF
from ITF import ITF

def INVdivC0grad(l0,m0,v,Grid):

   dim = np.shape(v)
   if len(dim)==2: v = np.reshape(v,tuple(dim)+(1,)) # (Matlab: a N1xN2 array is also N1xN2x1)

   if (len(dim)==2)or(len(dim)==3): # Conductivity case : here l0 not used and we pass k0 through m0 !!!

      Fv = TF(v)
      Fu = -Fv/(m0*(Grid.K1*Grid.K1+Grid.K2*Grid.K2+Grid.K3*Grid.K3))
      Fu[Grid.Ind1_0,Grid.Ind2_0,Grid.Ind3_0] = 0.
      u = ITF(Fu)

   else:  # Elasticity case

      u  = np.zeros(dim)
      Fu = np.zeros(dim,dtype=complex)

      Fv1=TF(v[:,:,:,0]); Fv2=TF(v[:,:,:,1]); Fv3=TF(v[:,:,:,2])

      NormK2 = Grid.K1*Grid.K1+Grid.K2*Grid.K2+Grid.K3*Grid.K3 # NormK.^2 (save a sqrt)
      ProdKFv = Grid.K1*Fv1 + Grid.K2*Fv2 + Grid.K3*Fv3
      Fu[:,:,:,0] = -Fv1/(m0*(NormK2)) + (l0+m0)*(ProdKFv)*Grid.K1/(m0*(l0+2*m0)*(NormK2**2))
      Fu[:,:,:,1] = -Fv2/(m0*(NormK2)) + (l0+m0)*(ProdKFv)*Grid.K2/(m0*(l0+2*m0)*(NormK2**2))
      Fu[:,:,:,2] = -Fv3/(m0*(NormK2)) + (l0+m0)*(ProdKFv)*Grid.K3/(m0*(l0+2*m0)*(NormK2**2))

      Fu[Grid.Ind1_0,Grid.Ind2_0,Grid.Ind3_0,0] = 0.
      Fu[Grid.Ind1_0,Grid.Ind2_0,Grid.Ind3_0,1] = 0.
      Fu[Grid.Ind1_0,Grid.Ind2_0,Grid.Ind3_0,2] = 0.

      u[:,:,:,0]=ITF(Fu[:,:,:,0]); u[:,:,:,1]=ITF(Fu[:,:,:,1]); u[:,:,:,2]=ITF(Fu[:,:,:,2])

   return u
