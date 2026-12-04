# ------------------------------------------------------------------------------
# SaltyFFTbox -- Python translation of the original Matlab/Octave code
# Python translation generated with Claude (Anthropic AI assistant)
# Original authors: Cédric Bellis  <bellis@lma.cnrs-mrs.fr>
#                   Renaud Ferrier <renaud.ferrier@emse.fr>
# Copyright (c) 2024 Cédric Bellis and Renaud Ferrier -- MIT License (see LICENSE)
# If you use SaltyFFTbox for your research, please cite:
#   C. Bellis and R. Ferrier, https://hal.science/hal-04211416v2/
# ------------------------------------------------------------------------------

# Function to expand a uniform field from condensed to full 2D or 3D
# discretization

import numpy as np

def expand(c,Grid):
   c = np.atleast_2d(c) # A list is treated as a Matlab row vector
   dim=np.shape(c)

   if dim[1]==6: # c is a symmetric tensor in vector form of length 6 locally
      cexp=np.zeros((Grid.N1,Grid.N2,Grid.N3,dim[1]))
      for j in range(dim[1]):
         cexp[:,:,:,j]=c.ravel(order='F')[j]

   elif ((dim[0]==3)and(dim[1]==3)): # c is a 3x3 tensor locally
      cexp=np.zeros((Grid.N1,Grid.N2,Grid.N3,3,3))
      for i in range(3):
         for j in range(3):
            cexp[:,:,:,i,j] = c[i,j]

   elif dim[1]==3: # c is a vector of length 3 locally
      cexp=np.zeros((Grid.N1,Grid.N2,Grid.N3,3))
      for j in range(dim[1]):
         cexp[:,:,:,j]=c.ravel(order='F')[j]

   return cexp
