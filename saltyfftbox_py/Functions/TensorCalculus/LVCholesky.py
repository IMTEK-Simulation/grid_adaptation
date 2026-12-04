# ------------------------------------------------------------------------------
# SaltyFFTbox -- Python translation of the original Matlab/Octave code
# Python translation generated with Claude (Anthropic AI assistant)
# Original authors: Cédric Bellis  <bellis@lma.cnrs-mrs.fr>
#                   Renaud Ferrier <renaud.ferrier@emse.fr>
# Copyright (c) 2024 Cédric Bellis and Renaud Ferrier -- MIT License (see LICENSE)
# If you use SaltyFFTbox for your research, please cite:
#   C. Bellis and R. Ferrier, https://hal.science/hal-04211416v2/
# ------------------------------------------------------------------------------

# List Vectorized Cholesky algorithm (for stiffness matrices)
# With an option to return inverse

# TODO maybe: somehow handle memory-wise the fact A is symmetric
# TODO: detect nonpositive cases (if easy)

# @input
 # A       : tensor of size n x d x d. List of matrices of size d.
 # inverse : boolean flag to compute the inverse of each matrix instead of Cholesky deconomposition

# @output
 # L    : such that A=LL' on each element
 # Ainv : the inverse of A on each element (returned if inverse==true)

import numpy as np

def LVCholesky(A,inverse=False):

   sze  = np.shape(A); dim = sze[-1] # Matrix dimension
   L    = np.zeros(sze,dtype=A.dtype)      # Initialize stuff

   # Compute Cholesky factorization such that A = LL'
   for i in range(dim):
      Buf2 = A[:,i,i]
      for k in range(i):
         Buf2 = Buf2 - L[:,i,k]**2
      L[:,i,i] = np.sqrt(Buf2)

      for j in range(i+1,dim):
         L[:,j,i] = A[:,i,j]
         for k in range(i):
            L[:,j,i] = L[:,j,i] - L[:,i,k]*L[:,j,k]
         L[:,j,i] = L[:,j,i]/L[:,i,i]

   if not inverse:
      Out = L
      return Out

   # Compute the inverse of L
   Linv = np.zeros(sze,dtype=A.dtype)
   for j in range(dim): # Loop on columns
      Linv[:,j,j] = 1 #./L(:,j,j); # Division is done inside next loop
      for i in range(j,dim): # Skip the first half i<j
         for k in range(i):
            Linv[:,i,j] = Linv[:,i,j] - L[:,i,k]*Linv[:,k,j]
         Linv[:,i,j] = Linv[:,i,j]/L[:,i,i]

   # Ainv = Linv'*Linv
   Ainv = np.zeros(sze,dtype=A.dtype)
   for i in range(dim):
      for j in range(dim):
         for k in range(min(i,j),dim): # skip the zeros k<j or k<i
            Ainv[:,i,j] = Ainv[:,i,j] + Linv[:,k,i]*Linv[:,k,j]

   Out = Ainv
   return Out
