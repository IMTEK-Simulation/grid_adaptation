# ------------------------------------------------------------------------------
# SaltyFFTbox -- Python translation of the original Matlab/Octave code
# Python translation generated with Claude (Anthropic AI assistant)
# Original authors: Cédric Bellis  <bellis@lma.cnrs-mrs.fr>
#                   Renaud Ferrier <renaud.ferrier@emse.fr>
# Copyright (c) 2024 Cédric Bellis and Renaud Ferrier -- MIT License (see LICENSE)
# If you use SaltyFFTbox for your research, please cite:
#   C. Bellis and R. Ferrier, https://hal.science/hal-04211416v2/
# ------------------------------------------------------------------------------

# List Vectorized LU algorithm (for weird matrices)
# With an option to return inverse

# TODO: maybe: Merge U and L through LU = L+U-I (i guess there is nothing to change in the algorithm, but it makes it hard to understand from the outside)

# @input
 # A       : tensor of size n x d x d. List of matrices of size d.
 # inverse : boolean flag to compute the inverse of each matrix instead of Cholesky deconomposition

# @output
 # L, U, P : such that PA=LU on each element
 # Ainv    : the inverse of A on each element (returned if inverse==true). Ainv = Uinv*Linv*P
 # Rem: in this Python version, the permutations stored in P are 0-based indices

import warnings
import numpy as np

def LVLU(A,inverse=False):

   sze = np.shape(A); dim = sze[-1]; nmat = sze[0] # Matrix dimension

   U = A.copy()            # Initialize U as A
   L = np.zeros(sze)       # Initialize L as identity
   for i in range(dim):
      L[:,i,i] = 1
   P = np.ones((nmat,1))*np.arange(dim) # P is a list of lists containing the permutations (by default, no permutations)

   for j in range(dim): # Loop on columns

      # Find zero diagonal terms and permute lines.
      # TODO: better implementation where we first find the indices, and then permute, instead of permuting again and again.
      for k in range(j+1,dim):
         #zenul = np.where( np.abs(U[:,j,j])<1e-15 )[0] # TODO: is the ceil right?
         zenul = np.where( np.abs(U[:,j,j])<np.abs(U[:,k,j]) )[0] # Find the biggest one to get the lowest floating point error
         if np.shape(zenul)[0] == 0: # We dont need anymore permutation
            break

         # Switch with next line where needed.
         for i in range(dim):
            buffer       = U[zenul,j,i]
            U[zenul,j,i] = U[zenul,k,i]
            U[zenul,k,i] = buffer

            buffer       = L[zenul,j,i]
            L[zenul,j,i] = L[zenul,k,i]
            L[zenul,k,i] = buffer

         buffer     = P[zenul,j]
         P[zenul,j] = P[zenul,k]  # Not directly k+1 because there might already have been a permutation before
         P[zenul,k] = buffer      # Not directly k   because there might already have been a permutation before

      if np.shape( np.where(np.abs(U[:,j,j])<1e-16)[0] )[0] != 0:
         warnings.warn('At least one matrix in the list is numerically singular') # TODO: see how spammy that is.

      for i in range(j+1,dim):
         Ubyjj    = U[:,i,j] / U[:,j,j]
         L[:,i,j] = Ubyjj

         for k in range(dim): #j+1:dim # TODO: If lower terms are never re-used in the algo, you could skip them... Or just zeroify them afterwards.
            U[:,i,k] = U[:,i,k] - Ubyjj * U[:,j,k]

   Ainv = 0

   if not inverse:
      Ainv = 0 # Placeholder
      return L,U,P,Ainv

   # Compute the inverse of L
   Linv = np.zeros(sze)
   for j in range(dim): # Loop on columns
      Linv[:,j,j] = 1
      for i in range(j,dim): # Skip the first half i<j
         for k in range(i):
            Linv[:,i,j] = Linv[:,i,j] - L[:,i,k]*Linv[:,k,j]
         # Linv[:,i,j] = Linv[:,i,j]/L[:,i,i] # This is useless as in our case we know diagonal terms of L are 1.

   # Compute the inverse of U (note: in this implementation, lower terms of U can be numerically non-zero, but theyre ignored).
   Uinv = np.zeros(sze)
   for j in range(dim): # Loop on lines
      Uinv[:,j,j] = 1 #./L(:,j,j); # Division is done inside next loop
      for i in range(j,dim): # Skip the first half i<j
         for k in range(i):
            Uinv[:,j,i] = Uinv[:,j,i] - U[:,k,i]*Uinv[:,j,k]
         Uinv[:,j,i] = Uinv[:,j,i]/U[:,i,i]

   # Inverse of A Ainv = Uinv*Linv
   Ainv = np.zeros(sze)
   for i in range(dim):
      for j in range(dim):
         for k in range(min(i,j),dim): # skip the zeros k<j or k<i
            Ainv[:,i,j] = Ainv[:,i,j] + Uinv[:,i,k]*Linv[:,k,j]

   # Permute columns back (apply P).
   Acop = Ainv.copy()
   for j in range(dim):
      for i in range(dim):
         for k in range(dim): # Thats a bit shitty. TODO: find a better way...
            changeme = np.where(P[:,j]==k)[0]
            Ainv[changeme,i,k] = Acop[changeme,i,j]

#   # DEBUG: re-compute product.
#   Id = np.eye(dim)
#   diff = 0
#   for i in range(dim):
#      for j in range(dim):
#         Piij = np.zeros(nmat)
#         for k in range(dim):
#            Piij = Piij + A[:,i,k]*Ainv[:,k,j]
#         diff = diff + np.sum((Piij-Id[i,j])**2)
#   ratio = diff/(dim*nmat) # Ratio between (squared of) Frobenius norms

   return L,U,P,Ainv
