# ------------------------------------------------------------------------------
# SaltyFFTbox -- Python translation of the original Matlab/Octave code
# Python translation generated with Claude (Anthropic AI assistant)
# Original authors: Cédric Bellis  <bellis@lma.cnrs-mrs.fr>
#                   Renaud Ferrier <renaud.ferrier@emse.fr>
# Copyright (c) 2024 Cédric Bellis and Renaud Ferrier -- MIT License (see LICENSE)
# If you use SaltyFFTbox for your research, please cite:
#   C. Bellis and R. Ferrier, https://hal.science/hal-04211416v2/
# ------------------------------------------------------------------------------

# Circular inclusions. TODO: rename discs

# @input
#  R         : list of radius of the circles (discs)
#  C1,C2     : list of centers of the circles
#  X,Y       : coordinates of the grid points
#  bilateral : (optional) : if true, use bilateral distance

# @output
#  Incl : boolean variable indicating the inside of the spheres
#  dist : signed distance to the surface of the sphere (not exact, but serves our purpose)

import numpy as np

def Spheres(R,C1,C2,X,Y,bilateral=False):

   R = np.atleast_1d(R); C1 = np.atleast_1d(C1); C2 = np.atleast_1d(C2) # Matlab scalars can be indexed

   Incl  = np.zeros(np.shape(Y))
   distI = np.zeros(np.shape(Y))
   distO = np.inf*np.ones(np.shape(Y))

   for j in range(len(R)):
      Incl = (Incl +
             (((X-C1[j])**2+(Y-C2[j])**2-(R[j])**2)<0) +
             (((X+1-C1[j])**2+(Y-C2[j])**2-(R[j])**2)<0) +
             (((X-C1[j])**2+(Y+1-C2[j])**2-(R[j])**2)<0) +
             (((X+1-C1[j])**2+(Y+1-C2[j])**2-(R[j])**2)<0) +
             (((X-1-C1[j])**2+(Y-C2[j])**2-(R[j])**2)<0) +
             (((X-C1[j])**2+(Y-1-C2[j])**2-(R[j])**2)<0) +
             (((X-1-C1[j])**2+(Y-1-C2[j])**2-(R[j])**2)<0) +
             (((X+1-C1[j])**2+(Y-1-C2[j])**2-(R[j])**2)<0) +
             (((X-1-C1[j])**2+(Y+1-C2[j])**2-(R[j])**2)<0))

      dist1 = np.maximum( distI, np.maximum(R[j]**2 - (X-C1[j])**2-(Y-C2[j])**2,0) )
      dist2 = np.maximum( np.maximum(R[j]**2 - (X+1-C1[j])**2-(Y-C2[j])**2,0) , np.maximum(R[j]**2 - (X-C1[j])**2-(Y+1-C2[j])**2,0) )
      dist3 = np.maximum( np.maximum(R[j]**2 - (X+1-C1[j])**2-(Y+1-C2[j])**2,0) , np.maximum(R[j]**2 - (X-1-C1[j])**2-(Y-C2[j])**2,0) )
      dist4 = np.maximum( np.maximum(R[j]**2 - (X-C1[j])**2-(Y-1-C2[j])**2,0) , np.maximum(R[j]**2 - (X-1-C1[j])**2-(Y-1-C2[j])**2,0) )
      dist5 = np.maximum( np.maximum(R[j]**2 - (X+1-C1[j])**2-(Y-1-C2[j])**2,0) , np.maximum(R[j]**2 - (X-1-C1[j])**2-(Y+1-C2[j])**2,0) )

      dist12 = np.maximum(dist1,dist2); dist34 = np.maximum(dist3,dist4)
      dist1234 = np.maximum(dist12,dist34)
      distI = np.maximum(dist1234,dist5)

      if bilateral: # Also compute distance outside
         dist1 = np.minimum( distO, np.maximum((X-C1[j])**2+(Y-C2[j])**2 - R[j]**2,0) )
         dist2 = np.minimum( np.maximum((X+1-C1[j])**2+(Y-C2[j])**2 - R[j]**2,0) , np.maximum((X-C1[j])**2+(Y+1-C2[j])**2 - R[j]**2,0) )
         dist3 = np.minimum( np.maximum((X+1-C1[j])**2+(Y+1-C2[j])**2 - R[j]**2,0) , np.maximum((X-1-C1[j])**2+(Y-C2[j])**2 - R[j]**2,0) )
         dist4 = np.minimum( np.maximum((X-C1[j])**2+(Y-1-C2[j])**2 - R[j]**2,0) , np.maximum((X-1-C1[j])**2+(Y-1-C2[j])**2 - R[j]**2,0) )
         dist5 = np.minimum( np.maximum((X+1-C1[j])**2+(Y-1-C2[j])**2 - R[j]**2,0) , np.maximum((X-1-C1[j])**2+(Y+1-C2[j])**2 - R[j]**2,0) )

         dist12 = np.minimum(dist1,dist2); dist34 = np.minimum(dist3,dist4)
         dist1234 = np.minimum(dist12,dist34)
         distO = np.minimum(dist1234,dist5)

   if bilateral:
      dist = np.maximum(distO,distI)
   else:
      dist = distI
   dist = np.sqrt(dist)

   Incl = (Incl!=0)
   return Incl,dist
