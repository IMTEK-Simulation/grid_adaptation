# ------------------------------------------------------------------------------
# SaltyFFTbox -- Python translation of the original Matlab/Octave code
# Python translation generated with Claude (Anthropic AI assistant)
# Original authors: Cédric Bellis  <bellis@lma.cnrs-mrs.fr>
#                   Renaud Ferrier <renaud.ferrier@emse.fr>
# Copyright (c) 2024 Cédric Bellis and Renaud Ferrier -- MIT License (see LICENSE)
# If you use SaltyFFTbox for your research, please cite:
#   C. Bellis and R. Ferrier, https://hal.science/hal-04211416v2/
# ------------------------------------------------------------------------------

# Computes a field of stiffness matrices obtained via variants of Composite Pixel methods for Voronoi interfaces

# /!\ The two domains are bulk and interphase. Note that if none of the corners of a pixel is inside the interphase, the pixel will be marked as full bulk.

# The methods are:
#  Voigt, Reuss
#  Voigt-Reuss mean. TODO
#  Hashin-Shtrikman, seen in "Combining Galerkin approximation techniques etc". Brisard & Dormieux, 2012. FIXME: strange results...
#  Laminate mixing from "Use of composite voxels in FFT-based homogenization". Kabel, Merkert & Schneider, 2015.

# TODO: for now it only works in 2D. But it should be really easy to generalize. normally
# TODO: arguments lam0 and mu0 are only used with Hashin-Shtrikman.

# Remark: for all those formulae except Laminate, this Hooke tensor stuff is overkill as the resulting behaviour is isotropic.
# But this whole stuff could easily be generalized to any elasticity law now.

# @input
 # seeds   : Voronoi seeds
 # bounds  : structure that gives xmax, xmin, ymax and ymin, the periodic boundaries of the rectangular domain
 # Grid    : Grid structure
 # batch   : Size of batch for vectorization (decrease if Ram overload)
 # lamBulk :
 # muBulk  : Elasticity constants for the bulk and the interphases
 # lamInt  :
 # muInt   :
 # lendam  : (half of) Interphase width
 # method  : 'Voigt', 'Reuss', 'HS' or 'Laminate'
 # lam0    :
 # mu0     : Elastic properties of the Reference medium (for Hashin-Shtrikman)

# @output
 # matLaw : elastic material law for all pixels

import copy
import numpy as np
from types import SimpleNamespace
from Voronoi import Voronoi
from gaussPt1d import gaussPt1d
from LVCholesky import LVCholesky
from LVLU import LVLU
from elasticity_H import elasticity_H

def CPVoronoi( seeds, bounds, Grid, batch, lamBulk, muBulk, lamInt, muInt, lendam, method, lam0=None, mu0=None ):

   # Compute the two stiffness (and compliance) matrices
   HBulk = np.array([[ lamBulk+2*muBulk, lamBulk         , lamBulk         , 0       , 0       , 0        ],
                     [ lamBulk         , lamBulk+2*muBulk, lamBulk         , 0       , 0       , 0        ],
                     [ lamBulk         , lamBulk         , lamBulk+2*muBulk, 0       , 0       , 0        ],
                     [ 0               , 0               , 0               , 2*muBulk, 0       , 0        ],
                     [ 0               , 0               , 0               , 0       , 2*muBulk, 0        ],
                     [ 0               , 0               , 0               , 0       , 0       , 2*muBulk ]])
   HmBulk = np.linalg.inv(HBulk)

   HInt = np.array([[ lamInt+2*muInt, lamInt        , lamInt        , 0      , 0      , 0       ],
                    [ lamInt        , lamInt+2*muInt, lamInt        , 0      , 0      , 0       ],
                    [ lamInt        , lamInt        , lamInt+2*muInt, 0      , 0      , 0       ],
                    [ 0             , 0             , 0             , 2*muInt, 0      , 0       ],
                    [ 0             , 0             , 0             , 0      , 2*muInt, 0       ],
                    [ 0             , 0             , 0             , 0      , 0      , 2*muInt ]])
   HmInt = np.linalg.inv(HInt)

   stiffMat1 = np.zeros((Grid.nelems,6,6)) # Stores pixel-wise stiffness matrix

   # Recognize method
   doVoigt = False; doReuss = False; doMean = False
   doHS = False; doLaminate = False

   if method == 'Voigt':
      doVoigt = True
   elif method == 'Reuss':
      doReuss = True
   elif method == 'Mean':
      doVoigt = True; doReuss = True; doMean = True
   elif method == 'HS' or method == 'Hashin' or method == 'Hashin-Shtrikman':
      doHS = True
   elif method == 'Laminate':
      doLaminate = True

   # Grid points are assumed to be at the center of the pixels. Compute the pixels corners
   Xp = np.zeros(np.shape(Grid.X))
   Xp[0:-1,:] = Grid.X[1:,:]
   Xp[-1,:] = Grid.X[0,:] + (bounds.xmax-bounds.xmin) # Periodicity

   Yp = np.zeros(np.shape(Grid.Y))
   Yp[:,0:-1] = Grid.Y[:,1:]
   Yp[:,-1] = Grid.Y[:,0] + (bounds.ymax-bounds.ymin) # Periodicity

   CorGrid = copy.copy(Grid) # A grid that contains the corner points
   CorGrid.X = .5*(Grid.X+Xp); CorGrid.Y = .5*(Grid.Y+Yp) # FIXME: does not work exactly with adaptive grid. Estimate how problematic it is.
   CorGrid.xmax = np.max(CorGrid.X); CorGrid.ymax = np.max(CorGrid.Y)
   CorGrid.xmin = np.min(CorGrid.X); CorGrid.ymin = np.min(CorGrid.Y)

   # For each pixel center, store index of its 4 corners (actually at this stage its index-1)
   ppx = np.arange(Grid.N1)[:,None] * np.ones((1,Grid.N2))
   pmx = ppx-1
   ppy = np.ones((Grid.N1,1)) * np.arange(Grid.N2)[None,:]
   pmy = ppy-1

   # At this stage, some indices are higher than N1 (or N2) or lower than 0
   # Now we have to handle periodicity
   # /!\ here indices are still from 0 to N1-1
   pmx = np.mod(pmx,Grid.N1); ppx = np.mod(ppx,Grid.N1)
   pmy = np.mod(pmy,Grid.N2); ppy = np.mod(ppy,Grid.N2)

   # Multi-Index of the corner points
   # (no +1 here because Python indices go from 0 to N1*N2-1)
   Imm = pmx + Grid.N1*pmy; Imm = Imm.ravel(order='F').astype(int)
   Ipm = ppx + Grid.N1*pmy; Ipm = Ipm.ravel(order='F').astype(int)
   Imp = pmx + Grid.N1*ppy; Imp = Imp.ravel(order='F').astype(int)
   Ipp = ppx + Grid.N1*ppy; Ipp = Ipp.ravel(order='F').astype(int)

   _,distI  = Voronoi( seeds, bounds, CorGrid, batch ) # Distances to interface for corner points
   distIlist = np.ravel(distI,order='F')

   levelSet = distIlist-lendam # Levelset function: negative in the interphase and positive otherwise. Equal to the distance to interphase

   ok1 = np.where( levelSet[Imm]*levelSet[Ipm]>0 )[0]
   ok2 = np.where( levelSet[Ipm]*levelSet[Imp]>0 )[0]
   ok3 = np.where( levelSet[Imp]*levelSet[Ipp]>0 )[0]
   okList = np.intersect1d( np.intersect1d(ok1,ok2), ok3 ) # List of non-composite pixels
   okpos = np.intersect1d( okList, np.where(levelSet[Imm]>0)[0] ) # List of positive non-composite pixels
   okneg = np.setdiff1d( okList, okpos ) # List of negative non-composite pixels

   # Store stiffness matrices for "easy" pixels
   for i in range(6):
      for j in range(6):
         stiffMat1[okpos,i,j] = HBulk[i,j]
         stiffMat1[okneg,i,j] = HInt[i,j]

#   # Handle homogenous voxels. Its a debug feature
#   bulkRatioTot = np.zeros(Grid.nelems)
#   bulkRatioTot[okpos] = 1

   # Handle composite voxels
   compList = np.setdiff1d( np.arange(Grid.nelems), okList ) # List of composite voxels
   ncomp    = len(compList)

   #Xlist = CorGrid.X.ravel(order='F'); Ylist = CorGrid.Y.ravel(order='F')

   # Integrate the positive part of the levelSet function to get the bulk ratio per pixel. TODO if easy: some kind of exact integration
   bulkRatio = np.zeros(ncomp) # Ratio of bulk (positive levelSet) surface
   Ng = 11 # Nb of Gauss points in each direction. Adjust this number if needed.
   Xg,Wg = gaussPt1d(Ng) # Gauss integration.
   for i in range(Ng):
      xg = Xg[i]
      for j in range(Ng):
         yg = Xg[j]

         # This here is an attempt at an alternative approach, which does not change much (except its longer to compute)
         # Coordinates of the Gauss points
#         Xglist = Xlist[Imm[compList]]*(1-xg)*(1-yg) + Xlist[Ipm[compList]]*xg*(1-yg) + \
#                  Xlist[Imp[compList]]*(1-xg)*yg     + Xlist[Ipp[compList]]*xg*yg
#         Yglist = Ylist[Imm[compList]]*(1-xg)*(1-yg) + Ylist[Ipm[compList]]*xg*(1-yg) + \
#                  Ylist[Imp[compList]]*(1-xg)*yg     + Ylist[Ipp[compList]]*xg*yg
#
#         # Put stuff in a grid structure to use Voronoi tesselation on it
#         GridG = copy.copy(Grid)
#         GridG.X = Xglist; GridG.Y = Yglist
#         GridG.nelems = ncomp
#         _,distG  = Voronoi( seeds, bounds, GridG, batch ) # Distances to Gauss points
#         distglist = np.ravel(distG,order='F')
#
#         bulkRatio[distglist>lendam] = bulkRatio[distglist>lendam] + Wg[i]*Wg[j]

         lvlsetxy = (levelSet[Imm[compList]]*(1-xg)*(1-yg) + levelSet[Ipm[compList]]*xg*(1-yg) +
                     levelSet[Imp[compList]]*(1-xg)*yg     + levelSet[Ipp[compList]]*xg*yg)      # Evaluate levelset at (xg,yg)

         bulkRatio[lvlsetxy>0] = bulkRatio[lvlsetxy>0] + Wg[i]*Wg[j]

#   bulkRatioTot[compList] = bulkRatio # Its a debug feature

#   # DEBUG PLOT
#   dbgfield = bulkRatioTot
#   dbgfield = np.reshape(dbgfield,(Grid.N1,Grid.N2),order='F')
#   plt.figure()
#   plt.pcolormesh(Grid.X[:,:,0],Grid.Y[:,:,0],dbgfield,shading='auto'); plt.title('Debug Plot'); plt.colorbar()
#   plt.axis('equal')
#   # END DBG PLOT

   ## Estimators
   if doVoigt:
      for i in range(6):
         for j in range(6):
            stiffMat1[compList,i,j] = HBulk[i,j]*bulkRatio + HInt[i,j]*(1-bulkRatio)

   if doReuss:
      compMat1 = np.zeros((ncomp,6,6)) # Compliance matrix
      for i in range(6):
         for j in range(6):
            compMat1[:,i,j] = HmBulk[i,j]*bulkRatio + HmInt[i,j]*(1-bulkRatio)
      stiffMat1[compList,:,:] = LVCholesky(compMat1,True) # Inverse of compliance

   # TODO: implement the Mean

   if doHS: # TODO: be sure I understood that one right...
      H0 = np.array([[ lam0+2*mu0, lam0      , lam0      , 0    , 0    , 0     ],
                     [ lam0      , lam0+2*mu0, lam0      , 0    , 0    , 0     ],
                     [ lam0      , lam0      , lam0+2*mu0, 0    , 0    , 0     ],
                     [ 0         , 0         , 0         , 2*mu0, 0    , 0     ],
                     [ 0         , 0         , 0         , 0    , 2*mu0, 0     ],
                     [ 0         , 0         , 0         , 0    , 0    , 2*mu0 ]])

      DHBulk = HBulk-H0; DHInt = HInt-H0 # Differential stiffness
      DSBulk = np.linalg.inv(DHBulk); DSInt = np.linalg.inv(DHInt) # Inverse of differential stiffness
      DcompMat1  = np.zeros((ncomp,6,6)) # Delta Compliance matrix
      DstiffMat1 = np.zeros((ncomp,6,6))
      for i in range(6):
         for j in range(6):
            DcompMat1[:,i,j] = DSBulk[i,j]*bulkRatio + DSInt[i,j]*(1-bulkRatio)
      _,_,_,DstiffMat1 = LVLU(DcompMat1,True) # Inverse of differential compliance (ie. ~differential stiffness). No Chelesky here as its not always positive
      # FIXME: Apparently, the resulting behavior law is not always definite positive... is that normal?

      for i in range(6): # Add reference material
         for j in range(6):
            stiffMat1[compList,i,j] = DstiffMat1[:,i,j] + H0[i,j]

   if doLaminate: # Laminate mixing... its a tad bit more complex than the other.

      # Compute the gradient (via gradients of levelSet on shape functions).
      Gx = -.5*levelSet[Imm[compList]] + .5*levelSet[Ipm[compList]] - .5*levelSet[Imp[compList]] + .5*levelSet[Ipp[compList]]
      Gy = -.5*levelSet[Imm[compList]] - .5*levelSet[Ipm[compList]] + .5*levelSet[Imp[compList]] + .5*levelSet[Ipp[compList]]

      # Get gradient in physical space (if the grid is not regular)
      if hasattr(Grid,'F'):
         Fx = Grid.F[:,:,:,0]; Fy = Grid.F[:,:,:,1]; Fxy = Grid.F[:,:,:,2]
         Fxlist = Fx.ravel(order='F');    Fxlist = Fxlist[compList]
         Fylist = Fy.ravel(order='F');    Fylist = Fylist[compList]
         Fxylist = Fxy.ravel(order='F');  Fxylist = Fxylist[compList]
         Jlist = Grid.J.ravel(order='F'); Jlist = Jlist[compList]

         gx = (Fylist*Gx   - Fxylist*Gy) / Jlist
         gy = (-Fxylist*Gx + Fxlist*Gy ) / Jlist
         Gx = gx; Gy = gy

      # Normalize gradient of levelSet to get normal to interface
      NG = np.sqrt(Gx**2+Gy**2)   # Norm of the gradient
      n1 = Gx/NG; n2 = Gy/NG # Normal is the gradient divided by its norm
      n3 = 0

      # Compute Tensor P (Voigt notation). Thats a bit ugly, but i'm not sure how to do better
      # Note that this P is not symmetric in Voigt notation. TODO: decide if thats a problem...
      P = np.zeros((ncomp,6,6))

      P[:,0,0] = 2*n1**2 - n1**4
      P[:,0,1] = -n1**2*n2**2
      P[:,0,2] = -n1**2*n3**2
      P[:,0,3] = 2*n1*n2 - 2*n1**3*n2
      P[:,0,4] = 2*n1*n3 - 2*n1**3*n3
      P[:,0,5] = -2*n1**2*n2*n3

      P[:,1,0] = -n1**2*n2**2
      P[:,1,1] = 2*n2**2 - n2**4
      P[:,1,2] = -n2**2*n3**2
      P[:,1,3] = 2*n1*n2 - 2*n1*n2**3
      P[:,1,4] = -2*n1*n2**2*n3
      P[:,1,5] = 2*n2*n3 - 2*n2**3*n3

      P[:,2,0] = -n1**2*n3**2
      P[:,2,1] = -n2**2*n3**2
      P[:,2,2] = 2*n3**2 - n3**4
      P[:,2,3] = -2*n1*n2*n3**2
      P[:,2,4] = 2*n1*n3 - 2*n1*n3**3
      P[:,2,5] = 2*n2*n3 - 2*n2*n3**3

      P[:,3,0] = n1*n2 - n1**3*n2
      P[:,3,1] = n1*n2 - n1*n2**3
      P[:,3,2] = -n1*n2*n3**2
      P[:,3,3] = n1**2+n2**2 - 2*n1**2*n2**2
      P[:,3,4] = n2*n3 - 2*n1**2*n2*n3
      P[:,3,5] = n1*n3 - 2*n1*n2**2*n3

      P[:,4,0] = n1*n3 - n1**3*n3
      P[:,4,1] = -n1*n2**2*n3
      P[:,4,2] = n1*n3 - n1*n3**3
      P[:,4,3] = n2*n3 - 2*n1**2*n2*n3
      P[:,4,4] = n1**2+n3**2 - 2*n1**2*n3**2
      P[:,4,5] = n1*n2 - 2*n1*n2*n3**2

      P[:,5,0] = -n1**2*n2*n3
      P[:,5,1] = n2*n3 - n2**3*n3
      P[:,5,2] = n2*n3 - n2*n3**3
      P[:,5,3] = n1*n3 - 2*n1*n2**2*n3
      P[:,5,4] = n1*n2 - 2*n1*n2*n3**2
      P[:,5,5] = n2**2+n3**2 - 2*n2**2*n3**2

      # Max eigenvalue
      lb = np.max(np.linalg.eigvalsh(HBulk)); li = np.max(np.linalg.eigvalsh(HInt))
      ll = 1.1 * max(lb,li) # ll is > the maximal eignevalue

      # From now, we simply follow the formula from the paper of 2015
      DHBulk = HBulk-ll*np.eye(6); DHInt = HInt-ll*np.eye(6) # Differential stiffness
      DSBulk = np.linalg.inv(DHBulk); DSInt = np.linalg.inv(DHInt)   # Inverse of differential stiffness : (C-llI)^(-1)

      MatBulk = np.zeros((ncomp,6,6)) # P+ll*(C-llI)^(-1)
      MatInt  = np.zeros((ncomp,6,6))
      for i in range(6):
         for j in range(6):
            MatBulk[:,i,j] = P[:,i,j] + ll*DSBulk[i,j]
            MatInt[:,i,j]  = P[:,i,j] + ll*DSInt[i,j]

      _,_,_,IMatBulk = LVLU(MatBulk,True) # Inverse of those matrices
      _,_,_,IMatInt  = LVLU(MatInt,True)

      IIMat = np.zeros((ncomp,6,6)) # Average matrix
      for i in range(6):
         for j in range(6):
            IIMat[:,i,j] = IMatBulk[:,i,j]*bulkRatio + IMatInt[:,i,j]*(1-bulkRatio)

      _,_,_,IMat = LVLU(IIMat,True) # Re-invert it
      IMatbis = np.zeros((ncomp,6,6)) # I will soon be short of intermediate matrices names
      for i in range(6):
         for j in range(6):
            IMatbis[:,i,j] = 1/ll * (IMat[:,i,j]-P[:,i,j])

      _,_,_,Matbis = LVLU(IMatbis,True) # Never tired of inverting matrices
      stiffMat1[compList,:,:] = Matbis
      for i in range(6):
         stiffMat1[compList,i,i] = stiffMat1[compList,i,i] + ll # Add identity

   # Reorganize stiffMat.
   stiffMat = np.zeros(( Grid.N1, Grid.N2, 1, 6, 6 ))
   for i in range(6): # Rem: the Matlab code reads "for i=1:j", with j=6 at this stage
      for j in range(6):
         stiffMat1ij = stiffMat1[:,i,j]
         stiffMatij  = np.reshape( stiffMat1ij, (Grid.N1,Grid.N2), order='F' )
         stiffMat[:,:,0,i,j] = stiffMatij

   # Create matLaw structure
   matLaw = SimpleNamespace()
   matLaw.stiffMat = stiffMat
   matLaw.funct = elasticity_H

   return matLaw
