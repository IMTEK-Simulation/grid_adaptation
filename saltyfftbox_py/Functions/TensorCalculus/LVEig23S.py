# ------------------------------------------------------------------------------
# SaltyFFTbox -- Python translation of the original Matlab/Octave code
# Python translation generated with Claude (Anthropic AI assistant)
# Original authors: Cédric Bellis  <bellis@lma.cnrs-mrs.fr>
#                   Renaud Ferrier <renaud.ferrier@emse.fr>
# Copyright (c) 2024 Cédric Bellis and Renaud Ferrier -- MIT License (see LICENSE)
# If you use SaltyFFTbox for your research, please cite:
#   C. Bellis and R. Ferrier, https://hal.science/hal-04211416v2/
# ------------------------------------------------------------------------------

# This function computes the eigenvalues of a list of symmetric matrices of size 2x2 or 3x3
# The computation is list-vectorized

# Matrix format is ~Voigt: 11 22 12 or 11 22 33 12 13 23

# @input:
 # M : the list of matrices to compute the eigenvalues of size nx3 or nx6

# @output:
 # eival : the list of eignevalues, of size nx2 or nx3

import numpy as np

def LVEig23S(M):

   szM = np.shape(M)
   szI = szM[-1] # Matrix size

   if len(szM) > 2: # The array of matrices is of order more than 1
      nelem = int(np.prod(szM[0:-1]))
      M = np.reshape(M,(nelem,szI),order='F') # This is just for syntax actually
   else:
      nelem = szM[0]

   if szI == 3: # Matrix is 2x2. Characteristic polynomial is of order 2

      Det = (M[:,0]-M[:,1])**2 + 4*M[:,2]**2 # >0
      B   = M[:,0] + M[:,1] # Its actually -B

      sze        = 2
      eival      = np.zeros((nelem,sze))
      eival[:,0] = (B+np.sqrt(Det))/2
      eival[:,1] = (B-np.sqrt(Det))/2

   elif szI == 6: # Matrix is 3x3: see Smith, O.K. (1961). Eigenvalues of a symmetric 3x3 matrix. Communications of the ACM, 4(4), 168.
      # It looks like a grandma's cooking recipe, it smells like a grandma's cooking recipe, it tastes like a grandma's cooking recipe.
      # It is a grandma's cooking recipe. /!\ Only for symmetric matrices

      m = (M[:,0]+M[:,1]+M[:,2])/3  # tr(M)/3
      q = .5 * ( (M[:,0]-m)*(M[:,1]-m)*(M[:,2]-m) + 2*M[:,3]*M[:,4]*M[:,5]
                 - M[:,3]**2*(M[:,2]-m) - M[:,4]**2*(M[:,1]-m) - M[:,5]**2*(M[:,0]-m) ) # det(M-mI)/2
      p = ( (M[:,0]-m)**2 + (M[:,1]-m)**2 + (M[:,2]-m)**2 + 2*M[:,3]**2 + 2*M[:,4]**2 + 2*M[:,5]**2 ) / 6 # (M-mI):(M-mI)

      phi = np.arctan(np.sqrt(p**3-q**2)/q) / 3
      phi[phi<0] = np.pi + phi[phi<0] # For some reason, phi has to be in [0;pi]

      phi[np.isnan(phi)] = 0 # Sanity

      sze   = 3
      eival = np.zeros((nelem,sze))
      eival[:,0] = m + 2*np.sqrt(p)*np.cos(phi)
      eival[:,1] = m - np.sqrt(p) * (np.cos(phi)+np.sqrt(3)*np.sin(phi))
      eival[:,2] = m - np.sqrt(p) * (np.cos(phi)-np.sqrt(3)*np.sin(phi))
   else:
      raise ValueError('Matrix shape unrecognized')

   if len(szM) > 2: # Back to initial shape
      eival = np.reshape(eival,tuple(szM[0:-1])+(sze,),order='F')

   return eival
