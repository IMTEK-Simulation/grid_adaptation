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

# @input
 # seeds  : Nxd matrix of d-D coordinates of Voronoi seeds (center of voronoi cells)
 # bounds : structure that gives the periodicity of the geometry
 # Grid   : grid structure on which one wants to compute tesselation
 # batch  : max number of points to vectorize together (decrease if RAM overloars, increase otherwise)

# @output
 # first : closest seed for each pixel (seed number from 1 to nseed, as in the Matlab version)
 # distI : distance to closest interface per pixel

import numpy as np

def Voronoi( seeds, bounds, Grid, batch ): # TODO: an option to compute only first

   seeds = np.asarray(seeds,dtype=float)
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

   while offb < Grid.nelems: # Compute batches one after the other
      bbegin = offb # Begin of the batch (0-based)
      bend   = int(min(offb+npixb,Grid.nelems)) # End of the batch (excluded)

      dx = seedper[:,0][:,None]-pixls[bbegin:bend,0][None,:] # Table of differences /x
      dy = seedper[:,1][:,None]-pixls[bbegin:bend,1][None,:] # Table of differences /y
      crossDist2 = dx**2+dy**2 # Table of squared distances

      if dim == 3:
         dz = seedper[:,2][:,None]-pixls[bbegin:bend,2][None,:] # Table of differences /z
         crossDist2 = crossDist2+dz**2 # Table of squared distances

      ind = np.argsort(crossDist2,axis=0,kind='stable')
      first[bbegin:bend] = np.mod( ind[0,:], nseed ) + 1     # Closest seed (modulo for periodicity)

      distIloc = np.inf*np.ones(bend-bbegin)

      for no in range(1,nseed): # start at 2 because interface cannot be between ind(1) and itself. # TODO: find shorter way... and btw it should be 9*nseed or 27*nseed
         # Compute the distance of the point to one bissector.
         VBM = pixls[bbegin:bend,:] - seedper[ind[no,:],:] # Vector from second point to pixel
         VBA = seedper[ind[0,:],:]-seedper[ind[no,:],:] # Vector from second to first point

         if dim == 3: # TODO: evaluate performance loss by this if statement inside the loop...
            dotProd = np.abs( VBM[:,0]*VBA[:,0] + VBM[:,1]*VBA[:,1] + VBM[:,2]*VBA[:,2] )
            dBA = np.sqrt( VBA[:,0]**2 + VBA[:,1]**2 + VBA[:,2]**2 )
            dBM = np.sqrt( VBM[:,0]**2 + VBM[:,1]**2 + VBM[:,2]**2 )
         else: # dim == 2
            dotProd = np.abs( VBM[:,0]*VBA[:,0] + VBM[:,1]*VBA[:,1] ) # Norm of the dot product
            dBA = np.sqrt( VBA[:,0]**2 + VBA[:,1]**2 ) # Distance between first and second point
            dBM = np.sqrt( VBM[:,0]**2 + VBM[:,1]**2 ) # Distance between pixel and second point (okay, its equal to dist2)

         costheta = dotProd / (dBA*dBM) # Cosinus between the two directions
         distIB = dBM*costheta - dBA/2 # This is the distance to the bissector (make a drawing to understand)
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
