# ------------------------------------------------------------------------------
# SaltyFFTbox -- Python translation of the original Matlab/Octave code
# Python translation generated with Claude (Anthropic AI assistant)
# Original authors: Cédric Bellis  <bellis@lma.cnrs-mrs.fr>
#                   Renaud Ferrier <renaud.ferrier@emse.fr>
# Copyright (c) 2024 Cédric Bellis and Renaud Ferrier -- MIT License (see LICENSE)
# If you use SaltyFFTbox for your research, please cite:
#   C. Bellis and R. Ferrier, https://hal.science/hal-04211416v2/
# ------------------------------------------------------------------------------

# Tests on tensor transformations from and to Voigt
# Run from the root folder of saltyfftbox_py (as for the Matlab version)

import os, sys
import numpy as np
import matplotlib.pyplot as plt
plt.close('all')

for _root, _dirs, _files in os.walk('./Functions'): sys.path.insert(0,_root) # addpath(genpath('./Functions'))
sys.path.insert(0,'./devTools')
from tensor2voigt import tensor2voigt

lam = 2; mu = 1

# Voigt notation
HV = np.array([[ lam+2*mu, 2*mu, 2*mu, 0,0,0     ],
               [ 2*mu, lam+2*mu, 2*mu, 0,0,0     ],
               [ 2*mu, 2*mu, lam+2*mu, 0,0,0     ],
               [ 0   , 0   , 0       , 2*mu, 0,0 ],
               [ 0,0,0               , 0, 2*mu,0 ],
               [ 0,0,0               , 0, 0, 2*mu ]])

HT = np.zeros((3,3,3,3)) # Tensor notation
for i in range(3):
   for j in range(3):
      for k in range(3):
         for l in range(3):
            if i==k and j==l:
               HT[i,j,k,l] = HT[i,j,k,l] + 2*mu
            if i==j and k==l:
               HT[i,j,k,l] = HT[i,j,k,l] + lam

HT2V = tensor2voigt(HT)

PT = np.zeros((3,3,3,3))
n = np.random.rand(3)-.5
n = n/np.linalg.norm(n) # Normal vector
#n = np.array([2,0,0])

for i in range(3):
   for j in range(3):
      for k in range(3):
         for l in range(3):
            PT[i,j,k,l] = PT[i,j,k,l] - n[i]*n[j]*n[k]*n[l]
            if j==k:
               PT[i,j,k,l] = PT[i,j,k,l] + .5*n[i]*n[l]
            if i==k:
               PT[i,j,k,l] = PT[i,j,k,l] + .5*n[j]*n[l]
            if j==l:
               PT[i,j,k,l] = PT[i,j,k,l] + .5*n[i]*n[k]
            if i==l:
               PT[i,j,k,l] = PT[i,j,k,l] + .5*n[j]*n[k]

# See if PT is a projector. (it is if n has norm 1)
PTPT = np.zeros((3,3,3,3))
for i in range(3):
   for j in range(3):
      for k in range(3):
         for l in range(3):

            for i1 in range(3):
               for i2 in range(3):
                  PTPT[i,j,k,l] = PTPT[i,j,k,l] + PT[i,j,i1,i2]*PT[i1,i2,k,l]

PT2V = tensor2voigt(PT)

n1 = n[0]; n2 = n[1]; n3 = n[2]

# Simple product
#nn  = np.array([ n1**2 , n2**2 , n3**2 , n1*n2   , n1*n3   , n2*n3   ])
#nn2 = np.array([ n1**2 , n2**2 , n3**2 , 2*n1*n2 , 2*n1*n3 , 2*n2*n3 ])
#P11 = np.outer(nn,nn2)

P1 = np.array([[ n1**4       , n1**2*n2**2 , n1**2*n3**2 , 2*n1**3*n2    , 2*n1**3*n3    , 2*n1**2*n2*n3 ],
               [ n1**2*n2**2 , n2**4       , n2**2*n3**2 , 2*n1*n2**3    , 2*n1*n2**2*n3 , 2*n2**3*n3    ],
               [ n1**2*n3**2 , n2**2*n3**2 , n3**4       , 2*n1*n2*n3**2 , 2*n1*n3**3    , 2*n2*n3**3    ],
               [ n1**3*n2    , n1*n2**3    , n1*n2*n3**2 , 2*n1**2*n2**2 , 2*n1**2*n2*n3 , 2*n1*n2**2*n3 ],
               [ n1**3*n3    , n1*n2**2*n3 , n1*n3**3    , 2*n1**2*n2*n3 , 2*n1**2*n3**2 , 2*n1*n2*n3**2 ],
               [ n1**2*n2*n3 , n2**3*n3    , n2*n3**3    , 2*n1*n2**2*n3 , 2*n1*n2*n3**2 , 2*n2**2*n3**2 ]])

# Kroeneckers product
P2 = np.array([[ 2*n1**2, 0      , 0      , 2*n1*n2    , 2*n1*n3    , 0           ],
               [ 0      , 2*n2**2, 0      , 2*n1*n2    , 0          , 2*n2*n3     ],
               [ 0      , 0      , 2*n3**2, 0          , 2*n1*n3    , 2*n2*n3     ],
               [ n1*n2  , n1*n2  , 0      , n1**2+n2**2, n2*n3      , n1*n3       ],
               [ n1*n3  , 0      , n1*n3  , n2*n3      , n1**2+n3**2, n1*n2       ],
               [ 0      , n2*n3  , n2*n3  , n1*n3      , n1*n2      , n2**2+n3**2 ]])

PV = P2-P1

# P is supposed to be a projector (it is if n has norm 1)
PP = PV@PV
