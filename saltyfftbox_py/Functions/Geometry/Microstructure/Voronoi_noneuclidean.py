# ------------------------------------------------------------------------------
# SaltyFFTbox -- Python translation of the original Matlab/Octave code
# Python translation generated with Claude (Anthropic AI assistant)
# Original authors: Cédric Bellis  <bellis@lma.cnrs-mrs.fr>
#                   Renaud Ferrier <renaud.ferrier@emse.fr>
# Copyright (c) 2024 Cédric Bellis and Renaud Ferrier -- MIT License (see LICENSE)
# If you use SaltyFFTbox for your research, please cite:
#   C. Bellis and R. Ferrier, https://hal.science/hal-04211416v2/
# ------------------------------------------------------------------------------

# This function computes the periodic Voronoi tesselation from a set of seeds
# It uses non-euclidean dot products.
# TODO: Actually, C and D should be facultative arguments to "normal" Voronoi,
# which should call this one when they are given.
# /!\ C and D are supposed to be symmetric and positive definite, if they're not, expect weird things to happend /!\

# @input
 # seeds  : Nxd matrix of d-D coordinates of Voronoi seeds (center of voronoi cells)
 # bounds : structure that gives the periodicity of the geometry
 # Grid   : grid structure on which one wants to compute tesselation
 # batch  : max number of points to vectorize together (decrease if RAM overloars, increase otherwise)
 # C      : matrix for Non-Euclidean dot product for Voronoi tesselation (to get anisotropic tesselation)
 # D      : matrix for Non-Euclidean dot product for distance to the interface (i don't know what it can be used for, but ive done it bcz i could)

# @output
 # first : closest seed for each pixel (seed number from 1 to nseed, as in the Matlab version)
 # distI : distance to closest interface per pixel

import numpy as np

def Voronoi_noneuclidean( seeds, bounds, Grid, batch, C, D ): # TODO: an option to compute only first

   seeds = np.asarray(seeds,dtype=float)
   C = np.asarray(C,dtype=float); D = np.asarray(D,dtype=float)
   nseed = np.shape(seeds)[0] # Nb of seeds
   dim   = np.shape(seeds)[1] # Dimension (expected to be 2 or 3)

   dx = bounds.xmax-bounds.xmin
   dy = bounds.ymax-bounds.ymin
   pixls = np.column_stack(( np.ravel(Grid.X,order='F'), np.ravel(Grid.Y,order='F') )) # Get a list of vectors

   if dim == 3: # Extra 3D stuff
      dz = bounds.zmax-bounds.zmin
      pixls = np.column_stack(( pixls, np.ravel(Grid.Z,order='F') ))
      seedper = np.vstack(( seeds             , seeds+[dx,0,0]     , seeds+[-dx,0,0]     ,
                            seeds+[0,dy,0]    , seeds+[dx,dy,0]    , seeds+[-dx,dy,0]    ,
                            seeds+[0,-dy,0]   , seeds+[dx,-dy,0]   , seeds+[-dx,-dy,0]   ,
                            seeds+[0,0,dz]    , seeds+[dx,0,dz]    , seeds+[-dx,0,dz]    ,
                            seeds+[0,dy,dz]   , seeds+[dx,dy,dz]   , seeds+[-dx,dy,dz]   ,
                            seeds+[0,-dy,dz]  , seeds+[dx,-dy,dz]  , seeds+[-dx,-dy,dz]  ,
                            seeds+[0,0,-dz]   , seeds+[dx,0,-dz]   , seeds+[-dx,0,-dz]   ,
                            seeds+[0,dy,-dz]  , seeds+[dx,dy,-dz]  , seeds+[-dx,dy,-dz]  ,
                            seeds+[0,-dy,-dz] , seeds+[dx,-dy,-dz] , seeds+[-dx,-dy,-dz] ))
   else: # Normally dim == 2. TODO: defend against other values ?
      seedper = np.vstack(( seeds , seeds+[dx,0] , seeds-[dx,0] , seeds+[0,dy] , seeds-[0,dy] , seeds+[dx,dy] , seeds-[dx,dy] , seeds+[dx,-dy] , seeds-[dx,-dy] )) # Periodicity

   # We cut  the pixls in batches to have required maximal size (for RAM reasons)
   npixb = batch/nseed # Max nb of pixels per batch
   offb = 0 # Current batch index offset
   distI = np.zeros(Grid.nelems)
   first = np.zeros(Grid.nelems)

   CDC = C@np.linalg.inv(D)@C # Preleminary computation

   while offb < Grid.nelems: # Compute batches one after the other
      bbegin = offb # Begin of the batch (0-based)
      bend   = int(min(offb+npixb,Grid.nelems)) # End of the batch (excluded)

      dx = seedper[:,0][:,None]-pixls[bbegin:bend,0][None,:] # Table of differences /x
      dy = seedper[:,1][:,None]-pixls[bbegin:bend,1][None,:] # Table of differences /y
      crossDist2 = C[0,0]*dx**2 + C[1,1]*dy**2 + 2*C[0,1]*dx*dy # Table of squared distances

      if dim == 3:
         dz = seedper[:,2][:,None]-pixls[bbegin:bend,2][None,:] # Table of differences /z
         crossDist2 = crossDist2 + C[2,2]*dz**2 + 2*C[0,2]*dx*dz + 2*C[1,2]*dy*dz # Table of squared distances

      ind = np.argsort(crossDist2,axis=0,kind='stable')
      first[bbegin:bend] = np.mod( ind[0,:], nseed ) + 1     # Closest seed (modulo for periodicity)

      distIloc = np.inf*np.ones(bend-bbegin)

      for no in range(1,nseed): # start at 2 because interface cannot be between ind(1) and itself. # TODO: find shorter way... and btw it should be 9*nseed or 27*nseed

         # Here, we minimize (PM)'D(PM) under the constraint (AP)'C(AP) = (BP)'C(BP)
         # Using Lagrangian, and derivating, one get lambda (scalar Lagrange multiplier)
         # And then one gets the expression of PM, and the distance is (PM)'D(PM)

         # Compute the distance of the point to one bissector.
         VOM = pixls[bbegin:bend,:] # Vector from origin to pixel
         VOA = seedper[ind[0,:],:]  # Point A
         VOB = seedper[ind[no,:],:] # Point B
         VBA = VOA - VOB # Vector from second to first point

         num = (C[0,0]*VBA[:,0]*VOM[:,0] + C[1,1]*VBA[:,1]*VOM[:,1] +
                C[0,1]*VBA[:,0]*VOM[:,1] + C[1,0]*VBA[:,1]*VOM[:,0])
         den = CDC[0,0]*VBA[:,0]*VBA[:,0] + CDC[1,1]*VBA[:,1]*VBA[:,1] + 2*CDC[0,1]*VBA[:,0]*VBA[:,1]
         nA  = C[0,0]*VOA[:,0]*VOA[:,0] + C[1,1]*VOA[:,1]*VOA[:,1] + 2*C[0,1]*VOA[:,0]*VOA[:,1] # Norm of A
         nB  = C[0,0]*VOB[:,0]*VOB[:,0] + C[1,1]*VOB[:,1]*VOB[:,1] + 2*C[0,1]*VOB[:,0]*VOB[:,1] # Norm of B

         if dim == 3: # TODO: evaluate performance loss by this if statement inside the loop...
            num = num + (C[2,2]*VBA[:,2]*VOM[:,2] + C[0,2]*VBA[:,0]*VOM[:,2] + C[2,0]*VBA[:,2]*VOM[:,0] +
                         C[1,2]*VBA[:,1]*VOM[:,2] + C[2,1]*VBA[:,2]*VOM[:,1])
            den = den + CDC[2,2]*VBA[:,2]*VBA[:,2] + 2*CDC[0,2]*VBA[:,0]*VBA[:,2] + 2*CDC[1,2]*VBA[:,1]*VBA[:,2]
            nA  = nA  + C[2,2]*VOA[:,2]*VOA[:,2] + 2*C[0,2]*VOA[:,0]*VOA[:,2] + 2*C[1,2]*VOA[:,1]*VOA[:,2]
            nB  = nB  + C[2,2]*VOB[:,2]*VOB[:,2] + 2*C[0,2]*VOB[:,0]*VOB[:,2] + 2*C[1,2]*VOB[:,1]*VOB[:,2]

         #lambda = (num-.5*nA+.5*nB)/den; distIB = np.sqrt( lambda**2*den )
         distIB = np.abs(num-.5*nA+.5*nB) / np.sqrt(den)
         distIloc = np.minimum(distIloc,distIB)

      distI[bbegin:bend] = distIloc # Merge in big list
      offb = bend # Update offset

   shX = np.shape(Grid.X)
   if (len(shX)<2 or shX[1]==1) and (len(shX)<3 or shX[2]==1): # X and Y were given in simple list: nothing more to do
      return first,distI

   # If X and Y were given as 2 or 3D arrays, go back to 2 or 3D array format
   if dim == 3:
      first = np.reshape(first,(Grid.N1,Grid.N2,Grid.N3),order='F') # Back to tensor format
      distI = np.reshape(distI,(Grid.N1,Grid.N2,Grid.N3),order='F')
   else: # dim == 2
      first = np.reshape(first,(Grid.N1,Grid.N2,1),order='F') # Back to tensor format (Matlab [N1,N2] == [N1,N2,1])
      distI = np.reshape(distI,(Grid.N1,Grid.N2,1),order='F')

   return first,distI
