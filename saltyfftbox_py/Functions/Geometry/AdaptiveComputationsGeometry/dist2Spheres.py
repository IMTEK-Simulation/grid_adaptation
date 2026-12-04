# ------------------------------------------------------------------------------
# SaltyFFTbox -- Python translation of the original Matlab/Octave code
# Python translation generated with Claude (Anthropic AI assistant)
# Original authors: Cédric Bellis  <bellis@lma.cnrs-mrs.fr>
#                   Renaud Ferrier <renaud.ferrier@emse.fr>
# Copyright (c) 2024 Cédric Bellis and Renaud Ferrier -- MIT License (see LICENSE)
# If you use SaltyFFTbox for your research, please cite:
#   C. Bellis and R. Ferrier, https://hal.science/hal-04211416v2/
# ------------------------------------------------------------------------------

# Compute distance to "spherical" inclusion
# Mean distance to the two closest spheres.
# This distance is smaller when spheres are close, but never vanishes

import numpy as np

def dist2Spheres(R,C1,C2,X,Y):

   d = 1.
   for j in range(len(R)):
      dmoy = 1. # Large value that will be overwritten
      for k in range(j+1,len(R)):
         #in cell
         dmoy = np.minimum( dmoy, (np.abs(np.sqrt((X-C1[j])**2+(Y-C2[j])**2)-R[j]) + np.abs(np.sqrt((X-C1[k])**2+(Y-C2[k])**2)-R[k]))/2 )

         # periodicity in j
         dmoy = np.minimum( dmoy, (np.abs(np.sqrt((X+1-C1[j])**2+(Y-C2[j])**2)-R[j]) + np.abs(np.sqrt((X-C1[k])**2+(Y-C2[k])**2)-R[k]))/2 )
         dmoy = np.minimum( dmoy, (np.abs(np.sqrt((X-C1[j])**2+(Y+1-C2[j])**2)-R[j]) + np.abs(np.sqrt((X-C1[k])**2+(Y-C2[k])**2)-R[k]))/2 )
         dmoy = np.minimum( dmoy, (np.abs(np.sqrt((X+1-C1[j])**2+(Y+1-C2[j])**2)-R[j]) + np.abs(np.sqrt((X-C1[k])**2+(Y-C2[k])**2)-R[k]))/2 )
         dmoy = np.minimum( dmoy, (np.abs(np.sqrt((X-1-C1[j])**2+(Y-C2[j])**2)-R[j]) + np.abs(np.sqrt((X-C1[k])**2+(Y-C2[k])**2)-R[k]))/2 )
         dmoy = np.minimum( dmoy, (np.abs(np.sqrt((X-C1[j])**2+(Y-1-C2[j])**2)-R[j]) + np.abs(np.sqrt((X-C1[k])**2+(Y-C2[k])**2)-R[k]))/2 )
         dmoy = np.minimum( dmoy, (np.abs(np.sqrt((X-1-C1[j])**2+(Y-1-C2[j])**2)-R[j]) + np.abs(np.sqrt((X-C1[k])**2+(Y-C2[k])**2)-R[k]))/2 )
         dmoy = np.minimum( dmoy, (np.abs(np.sqrt((X+1-C1[j])**2+(Y-1-C2[j])**2)-R[j]) + np.abs(np.sqrt((X-C1[k])**2+(Y-C2[k])**2)-R[k]))/2 )
         dmoy = np.minimum( dmoy, (np.abs(np.sqrt((X-1-C1[j])**2+(Y+1-C2[j])**2)-R[j]) + np.abs(np.sqrt((X-C1[k])**2+(Y-C2[k])**2)-R[k]))/2 )

         # periodicity in k
         dmoy = np.minimum( dmoy, (np.abs(np.sqrt((X+1-C1[k])**2+(Y-C2[k])**2)-R[k]) + np.abs(np.sqrt((X-C1[j])**2+(Y-C2[j])**2)-R[j]))/2 )
         dmoy = np.minimum( dmoy, (np.abs(np.sqrt((X-C1[k])**2+(Y+1-C2[k])**2)-R[k]) + np.abs(np.sqrt((X-C1[j])**2+(Y-C2[j])**2)-R[j]))/2 )
         dmoy = np.minimum( dmoy, (np.abs(np.sqrt((X+1-C1[k])**2+(Y+1-C2[k])**2)-R[k]) + np.abs(np.sqrt((X-C1[j])**2+(Y-C2[j])**2)-R[j]))/2 )
         dmoy = np.minimum( dmoy, (np.abs(np.sqrt((X-1-C1[k])**2+(Y-C2[k])**2)-R[k]) + np.abs(np.sqrt((X-C1[j])**2+(Y-C2[j])**2)-R[j]))/2 )
         dmoy = np.minimum( dmoy, (np.abs(np.sqrt((X-C1[k])**2+(Y-1-C2[k])**2)-R[k]) + np.abs(np.sqrt((X-C1[j])**2+(Y-C2[j])**2)-R[j]))/2 )
         dmoy = np.minimum( dmoy, (np.abs(np.sqrt((X-1-C1[k])**2+(Y-1-C2[k])**2)-R[k]) + np.abs(np.sqrt((X-C1[j])**2+(Y-C2[j])**2)-R[j]))/2 )
         dmoy = np.minimum( dmoy, (np.abs(np.sqrt((X+1-C1[k])**2+(Y-1-C2[k])**2)-R[k]) + np.abs(np.sqrt((X-C1[j])**2+(Y-C2[j])**2)-R[j]))/2 )
         dmoy = np.minimum( dmoy, (np.abs(np.sqrt((X-1-C1[k])**2+(Y+1-C2[k])**2)-R[k]) + np.abs(np.sqrt((X-C1[j])**2+(Y-C2[j])**2)-R[j]))/2 )
      d = np.minimum(d,dmoy)
   return d
