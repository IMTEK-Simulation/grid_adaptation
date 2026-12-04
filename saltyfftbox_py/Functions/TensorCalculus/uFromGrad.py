# ------------------------------------------------------------------------------
# SaltyFFTbox -- Python translation of the original Matlab/Octave code
# Python translation generated with Claude (Anthropic AI assistant)
# Original authors: Cédric Bellis  <bellis@lma.cnrs-mrs.fr>
#                   Renaud Ferrier <renaud.ferrier@emse.fr>
# Copyright (c) 2024 Cédric Bellis and Renaud Ferrier -- MIT License (see LICENSE)
# If you use SaltyFFTbox for your research, please cite:
#   C. Bellis and R. Ferrier, https://hal.science/hal-04211416v2/
# ------------------------------------------------------------------------------

# Computes u from its gradient.

# min(epsi-G*u)^2 => u = inv(G'*G)*G'*epsi.
# Rem: if div(u)=0, this simplifies a lot because G'*G is diagonal.
# In that case, just use Fu1 = 2*1i./(Grid.K1.^2+Grid.K2.^2+Grid.K3.^2) .* (Fepsi11.*Grid.K1+Fepsi12.*Grid.K2+Fepsi13.*Grid.K3);
# And same thing for Fu2 and Fu3.
# TODO: be sure the above formula is valid only if div(u)=0

# TODO: check compatibility of epsi
# TODO: see if there is a way to do that analytically

import numpy as np
from TF import TF
from ITF import ITF
from LVCholesky import LVCholesky

def uFromGrad(epsi,Grid):

   Fepsi = np.zeros((Grid.nelems,9),dtype=complex)
   for i in range(3):
      for j in range(3):
         Feps = TF(epsi[:,:,:,i,j])
         Fepsi[:,3*i+j] = Feps.ravel(order='F')

   G = np.zeros((Grid.nelems,9,3),dtype=complex)
   G[:,0,0] = 1j*Grid.K1.ravel(order='F'); G[:,1,0] = 1j*Grid.K2.ravel(order='F'); G[:,2,0] = 1j*Grid.K3.ravel(order='F')
   G[:,3,1] = 1j*Grid.K1.ravel(order='F'); G[:,4,1] = 1j*Grid.K2.ravel(order='F'); G[:,5,1] = 1j*Grid.K3.ravel(order='F')
   G[:,6,2] = 1j*Grid.K1.ravel(order='F'); G[:,7,2] = 1j*Grid.K2.ravel(order='F'); G[:,8,2] = 1j*Grid.K3.ravel(order='F')

   GtG    = np.zeros((Grid.nelems,3,3),dtype=complex) # G'*G
   Gtepsi = np.zeros((Grid.nelems,3),dtype=complex)   # G'*epsi
   for i in range(3):
      for j in range(3):
         for k in range(9):
            GtG[:,i,j] = GtG[:,i,j] + G[:,k,i]*G[:,k,j]
      for k in range(9):
         Gtepsi[:,i] = Gtepsi[:,i] + G[:,k,i]*Fepsi[:,k]

   invGtG = LVCholesky(GtG,True) # List-vectorized inverse of GtG via Cholesky factorization.
   # TODO: would be more effective to post-process the factorization to solve linear system...
   # Rem: GtG is a negative matrix (squared of imaginary). TODO: understand why Cholesky works...

   Fu = np.zeros((Grid.nelems,3),dtype=complex) # inv(G*G')*G'*epsi
   u  = np.zeros((Grid.N1,Grid.N2,Grid.N3,3))
   for i in range(3):
      for j in range(3):
         Fu[:,i] = Fu[:,i] + invGtG[:,i,j]*Gtepsi[:,j]
      Fur = np.reshape(Fu[:,i],(Grid.N1,Grid.N2,Grid.N3),order='F'); Fur[Grid.Ind1_0,Grid.Ind2_0,Grid.Ind3_0] = 0
      u[:,:,:,i] = ITF(Fur)

   return u
