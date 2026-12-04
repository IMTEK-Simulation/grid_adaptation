# ------------------------------------------------------------------------------
# SaltyFFTbox -- Python translation of the original Matlab/Octave code
# Python translation generated with Claude (Anthropic AI assistant)
# Original authors: Cédric Bellis  <bellis@lma.cnrs-mrs.fr>
#                   Renaud Ferrier <renaud.ferrier@emse.fr>
# Copyright (c) 2024 Cédric Bellis and Renaud Ferrier -- MIT License (see LICENSE)
# If you use SaltyFFTbox for your research, please cite:
#   C. Bellis and R. Ferrier, https://hal.science/hal-04211416v2/
# ------------------------------------------------------------------------------

# Spherical inclusions.

# @input
#  R         : list of radiuses
#  C1,C2,C3  : list of centers of the spheres
#  X,Y,Z     : coordinates of the grid points

# @output
#  Incl : boolean variable indicating the inside of the spheres

import numpy as np

def Spheres3D(R,C1,C2,C3,X,Y,Z):

   R = np.atleast_1d(R); C1 = np.atleast_1d(C1); C2 = np.atleast_1d(C2); C3 = np.atleast_1d(C3) # Matlab scalars can be indexed

   Incl  = np.zeros(np.shape(Y))

   for j in range(len(R)):
      Incl = (Incl +
             (((X-C1[j])**2   + (Y-C2[j])**2   + (Z-C3[j])**2   - (R[j])**2)<0) +
             (((X+1-C1[j])**2 + (Y-C2[j])**2   + (Z-C3[j])**2   - (R[j])**2)<0) +
             (((X-C1[j])**2   + (Y+1-C2[j])**2 + (Z-C3[j])**2   - (R[j])**2)<0) +
             (((X+1-C1[j])**2 + (Y+1-C2[j])**2 + (Z-C3[j])**2   - (R[j])**2)<0) +
             (((X-1-C1[j])**2 + (Y-C2[j])**2   + (Z-C3[j])**2   - (R[j])**2)<0) +
             (((X-C1[j])**2   + (Y-1-C2[j])**2 + (Z-C3[j])**2   - (R[j])**2)<0) +
             (((X-1-C1[j])**2 + (Y-1-C2[j])**2 + (Z-C3[j])**2   - (R[j])**2)<0) +
             (((X+1-C1[j])**2 + (Y-1-C2[j])**2 + (Z-C3[j])**2   - (R[j])**2)<0) +
             (((X-1-C1[j])**2 + (Y+1-C2[j])**2 + (Z-C3[j])**2   - (R[j])**2)<0) +
             #
             (((X-C1[j])**2   + (Y-C2[j])**2   + (Z+1-C3[j])**2 - (R[j])**2)<0) +
             (((X+1-C1[j])**2 + (Y-C2[j])**2   + (Z+1-C3[j])**2 - (R[j])**2)<0) +
             (((X-C1[j])**2   + (Y+1-C2[j])**2 + (Z+1-C3[j])**2 - (R[j])**2)<0) +
             (((X+1-C1[j])**2 + (Y+1-C2[j])**2 + (Z+1-C3[j])**2 - (R[j])**2)<0) +
             (((X-1-C1[j])**2 + (Y-C2[j])**2   + (Z+1-C3[j])**2 - (R[j])**2)<0) +
             (((X-C1[j])**2   + (Y-1-C2[j])**2 + (Z+1-C3[j])**2 - (R[j])**2)<0) +
             (((X-1-C1[j])**2 + (Y-1-C2[j])**2 + (Z+1-C3[j])**2 - (R[j])**2)<0) +
             (((X+1-C1[j])**2 + (Y-1-C2[j])**2 + (Z+1-C3[j])**2 - (R[j])**2)<0) +
             (((X-1-C1[j])**2 + (Y+1-C2[j])**2 + (Z+1-C3[j])**2 - (R[j])**2)<0) +
             #
             (((X-C1[j])**2   + (Y-C2[j])**2   + (Z-1-C3[j])**2 - (R[j])**2)<0) +
             (((X+1-C1[j])**2 + (Y-C2[j])**2   + (Z-1-C3[j])**2 - (R[j])**2)<0) +
             (((X-C1[j])**2   + (Y+1-C2[j])**2 + (Z-1-C3[j])**2 - (R[j])**2)<0) +
             (((X+1-C1[j])**2 + (Y+1-C2[j])**2 + (Z-1-C3[j])**2 - (R[j])**2)<0) +
             (((X-1-C1[j])**2 + (Y-C2[j])**2   + (Z-1-C3[j])**2 - (R[j])**2)<0) +
             (((X-C1[j])**2   + (Y-1-C2[j])**2 + (Z-1-C3[j])**2 - (R[j])**2)<0) +
             (((X-1-C1[j])**2 + (Y-1-C2[j])**2 + (Z-1-C3[j])**2 - (R[j])**2)<0) +
             (((X+1-C1[j])**2 + (Y-1-C2[j])**2 + (Z-1-C3[j])**2 - (R[j])**2)<0) +
             (((X-1-C1[j])**2 + (Y+1-C2[j])**2 + (Z-1-C3[j])**2 - (R[j])**2)<0))

   Incl = (Incl!=0)
   return Incl
