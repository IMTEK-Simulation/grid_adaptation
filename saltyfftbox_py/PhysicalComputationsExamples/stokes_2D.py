# ------------------------------------------------------------------------------
# SaltyFFTbox -- Python translation of the original Matlab/Octave code
# Python translation generated with Claude (Anthropic AI assistant)
# Original authors: Cédric Bellis  <bellis@lma.cnrs-mrs.fr>
#                   Renaud Ferrier <renaud.ferrier@emse.fr>
# Copyright (c) 2024 Cédric Bellis and Renaud Ferrier -- MIT License (see LICENSE)
# If you use SaltyFFTbox for your research, please cite:
#   C. Bellis and R. Ferrier, https://hal.science/hal-04211416v2/
# ------------------------------------------------------------------------------

# Mesh enrichment and Stokes equation.
# Run from the root folder of saltyfftbox_py (as for the Matlab version)

import os, sys
from types import SimpleNamespace
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.colors import ListedColormap
plt.close('all')

for _root, _dirs, _files in os.walk('./Functions'): sys.path.insert(0,_root) # addpath(genpath('./Functions'))
sys.path.insert(0,'./physicalSolvers')                                         # addpath('./physicalSolvers')
from generateGrid import generateGrid
from Spheres import Spheres
from Voronoi_noneuclidean import Voronoi_noneuclidean
from blurNMove import blurNMove
from dual_stokes import dual_stokes
from uFromEpsilon import uFromEpsilon
from grad import grad
from stokesDFP import stokesDFP
from stokesDCG import stokesDCG
from stokesDFPM import stokesDFPM

## Parameters
n        = 2**7 # Grid width
m        = n    # Grid heigth
nspheres = 10#25   # Nb of spheres
Rmin     = .05  # Minimal sphere radius
Rmax     = .1   # Maximal sphere radius
plotfreq = 3    # Plotting frequency for the grid

# Grid adaptation parameters
amax = 10; amin = 1 # Max and min densities
w0           = Rmin/1 # Refining width
blurf        = 0       # Blur factor (size of Gaussian Filter in pixels). Should be relatively high because we sometimes have irregularities in the maps
nitpr        = 1000    # Max nb of iterations of the exterior iterative method
donttest     = False   # Flag to skip test on the MA residual (to use with nitpr=1)
tolMA        = 1e-2    # Tolerence for the Monge-Ampere equation.
deltaD       = .01     # Blur increment from which we start decreasing tolerance on MA. 0 to disable
hermite      = True    # If true, we use Hermite interpolation in Monge-Ampere. Else, Lagrange.

waitB     = True # Shall we display wait bars? (cause at some point theyre annoying)
figOutput = True # Shall we display figures?

computeStokes0 = True # Shall we do the Stokes computation on the regular mesh?
computeStokesM = True # Shall we do the Stokes computation on the morphed mesh?
gtype          = 'obstacles' #'crackpath'; #'obstacles'; # Geometry

# Physical model and resolution parameters
muf    = 1   # Fluid viscosity
mus    = np.inf  # Solid viscosity. For something serious, use Inf (yes it does converge)
#lendam = w0/10 # Interphase characteristic length. TODO: make an interphase
Tol    = 1e-6 # Stopping criterion for physical computation
niter  = 1000 # Nb iterations physical computation

if figOutput: # Stuff for figures
   from matplotlib_colormap import inferno_data
   dmap = ListedColormap(inferno_data)
   plt.rcParams.update({'font.size':16,'font.family':'serif','font.serif':['Times New Roman','Times','DejaVu Serif']}) # set(gca,'FontSize',16,'FontName','Times')

   # Compute display frequency.
   l1 = np.arange(0,n,plotfreq); l2 = np.arange(0,m,plotfreq)
   ltot = l1[:,None] + l2[None,:]*n
   ltot = ltot.ravel(order='F')
   redshape = (len(l1),len(l2))

## Build the grid and prepare computation
grid0 = generateGrid( n, m, 1, 1, 1, 1, .5 )

# Just a small extra structure that describes the rectangular geometry
bounds = SimpleNamespace()
bounds.xmin = 0; bounds.xmax = 1 # Unit square
bounds.ymin = 0; bounds.ymax = 1 #

np.random.seed(1) # Fix random seed (Rem: numpy's random numbers differ from Matlab's rng(1))
spheres = np.column_stack(( Rmin + (Rmax-Rmin)*np.random.rand(nspheres,1) , np.random.rand(nspheres,2) ))
#spheres = np.array([[ .1 , .5, .5 ]])
insS,distS = Spheres(spheres[:,0], spheres[:,1], spheres[:,2], grid0.X, grid0.Y, True) # Compute spheres

if gtype == 'crackpath':
   batch = 50e6 # RAM usage parameter
   nseed = 100   # nb of Voronoi seeds
   thkns = .005 # Half crack thickness
   aniso = 3  # cracks anisotropy ratio.
   seeds = np.random.rand(nseed,2) #seeds[:,1] = seeds[:,1]/aniso

   #first,distI = Voronoi( seeds, bounds, grid0, batch )
   C = np.array([[1,0],[0,1/aniso**2]]) #np.eye(2) # This pilots te preferential orientation of the cracks
   D = np.array([[1,0],[0,aniso**2]]) #np.eye(2) # This pilots the width of the cracks
   first,distI = Voronoi_noneuclidean( seeds, bounds, grid0, batch, C, D )

   spheresB = np.column_stack(( Rmin + (Rmax-Rmin)*np.random.rand(nspheres,1) , np.random.rand(nspheres,2) ))
   insB,distB = Spheres(spheresB[:,0], spheresB[:,1], spheresB[:,2], grid0.X, grid0.Y, True) # Compute spheres

   insV = np.zeros((grid0.N1,grid0.N2,1),dtype=bool)
   insV[distI<=thkns] = True

   insP = ((~(insV))|insS)&(~insB) # Intersection

   # TODO: adaptive strategy for crackpath?
else: # if gtype == 'inclusions'
   insP  = insS
   distI = distS

# Adaptive stuff
densitable = amin + (amax-amin) * np.exp( -distS**2/(2*w0**2) ) # TODO: its not at all the right strategy: one should in particular unrefine inside the inclusions

if figOutput:
   # Plot distance map
   plt.figure()
   plt.pcolormesh(grid0.X[:,:,0],grid0.Y[:,:,0],distI[:,:,0],shading='auto',cmap=dmap); plt.title('Distance map'); plt.colorbar()
   plt.axis('equal')
   plt.axis([grid0.xmin, grid0.xmax, grid0.ymin, grid0.ymax])

   # Plot density map
   plt.figure()
   plt.pcolormesh(grid0.X[:,:,0],grid0.Y[:,:,0],densitable[:,:,0],shading='auto',cmap=dmap); plt.title('Target density map'); plt.colorbar()
   plt.axis('equal')
   plt.axis([grid0.xmin, grid0.xmax, grid0.ymin, grid0.ymax])

gridM,bluri,_ = blurNMove(grid0,densitable,tolMA,deltaD,blurf,amax,amin,nitpr,bounds,waitB,hermite)

# Material parameters for regular grid
mun = muf*np.ones(n*m)
obstacles = np.flatnonzero(insP.ravel(order='F')); nobstacles = np.size(obstacles)
mun[obstacles] = mus; mun = np.reshape(mun,(n,m,1),order='F') # Put stuff back to matrix format

mu0n = 2/(1/mus+1/muf) # Background material (simply via average)

# Constitutive law structures for regular grid
const_lawN = SimpleNamespace(); const_lawN.mu = mun
const_lawN.funct = dual_stokes # The function that evaluates the stokes law

if figOutput:
   # Compute reduced grid: only some of the grid points, to make it actually readable
   xred = gridM.X.ravel(order='F')[ltot]; yred = gridM.Y.ravel(order='F')[ltot]
   xred = np.reshape(xred,redshape,order='F')
   yred = np.reshape(yred,redshape,order='F')

   # Display inclusions cartography
   plt.figure()
   plt.pcolormesh(grid0.X[:,:,0],grid0.Y[:,:,0],1/mun[:,:,0],shading='auto',cmap=dmap); plt.title('1/mu on homogeneous grid'); plt.colorbar()
   plt.axis('equal')
   plt.axis([gridM.xmin, gridM.xmax, gridM.ymin, gridM.ymax])

   # Display deformed grid
   plt.figure()
   plt.pcolormesh(grid0.X[:,:,0],grid0.Y[:,:,0],1/mun[:,:,0],shading='auto',cmap=dmap)
   plt.plot(xred,yred,color='#4DBEEE',linewidth=1.5)
   plt.plot(xred.T,yred.T,color='#D95319',linewidth=1.5)
   plt.axis('equal'); plt.axis([gridM.xmin, gridM.xmax, gridM.ymin, gridM.ymax])
   plt.title('Adapted grid using Monge-Ampere equation')

## Stokes computations.
GradP  = [1,0,0] # Average imposed pressure gradient

if computeStokes0:
   #sigi, Sig, gradp, reslist = stokesDFP( grid0, GradP, const_lawN, mu0n, obstacles, Tol, niter, waitB ) # Fixed point resolution
   sigi, Sig, gradp, reslist = stokesDCG( grid0, GradP, const_lawN, mu0n, obstacles, Tol, niter, waitB ) # Conjugate Gradient resolution

   sigtot = sigi + Sig # Total correction stress, such that div(sigtot)=gradp
   epsi = const_lawN.funct(const_lawN,sigtot) # Velocity symmetric gradient (With Stokes, its equal to its gradient itself BTW)

   # Get back to velocity
   v = uFromEpsilon(epsi,grid0)
   ux = v[:,:,:,0]; uy = v[:,:,:,1]

   # Control stuff: get gradient back
   epsit = grad(v,grid0)

   # Determine constant that nullifies velocity in the solid phase.
   # There cannot be rotational body motion because of periodicity
   uxl = ux.ravel(order='F'); uyl = uy.ravel(order='F')
   Vxs = np.sum(uxl[obstacles])/np.size(obstacles)
   Vys = np.sum(uyl[obstacles])/np.size(obstacles)
   ux = ux - Vxs
   uy = uy - Vys
   # Rem: in the Matlab code, uxl(~obstacles) applies ~ to the list of indices, which selects nothing (sum = 0). This is kept here.
   Vxav = 0./(grid0.nelems-np.size(obstacles)) - Vxs # Fluid mean velocity (x)
   Vyav = 0./(grid0.nelems-np.size(obstacles)) - Vys # Fluid mean velocity (y)

   Unorm = np.sqrt(ux**2+uy**2)

   if figOutput:

      plt.figure()
      plt.pcolormesh(grid0.X[:,:,0],grid0.Y[:,:,0],ux[:,:,0],shading='auto',cmap=dmap); plt.title('U_x'); plt.colorbar()
      plt.axis('equal')
      plt.axis([gridM.xmin, gridM.xmax, gridM.ymin, gridM.ymax])

      plt.figure()
      plt.pcolormesh(grid0.X[:,:,0],grid0.Y[:,:,0],uy[:,:,0],shading='auto',cmap=dmap); plt.title('U_y'); plt.colorbar()
      plt.axis('equal')
      plt.axis([gridM.xmin, gridM.xmax, gridM.ymin, gridM.ymax])

      plt.figure()
      plt.pcolormesh(grid0.X[:,:,0],grid0.Y[:,:,0],Unorm[:,:,0],shading='auto',cmap=dmap); plt.title('||U||'); plt.colorbar()
      plt.axis('equal')
      plt.axis([gridM.xmin, gridM.xmax, gridM.ymin, gridM.ymax])

      plt.figure()
      plt.pcolormesh(grid0.X[:,:,0],grid0.Y[:,:,0],gradp[:,:,0,0],shading='auto',cmap=dmap); plt.title('F_x'); plt.colorbar()
      plt.axis('equal')
      plt.axis([gridM.xmin, gridM.xmax, gridM.ymin, gridM.ymax])

      plt.figure()
      plt.pcolormesh(grid0.X[:,:,0],grid0.Y[:,:,0],gradp[:,:,0,1],shading='auto',cmap=dmap); plt.title('F_y'); plt.colorbar()
      plt.axis('equal')
      plt.axis([gridM.xmin, gridM.xmax, gridM.ymin, gridM.ymax])

## Adaptive grid stuff. FIXME: it does not work properly

if computeStokesM:
   insM,_ = Spheres(spheres[:,0], spheres[:,1], spheres[:,2], gridM.X, gridM.Y, True) # Compute spheres

   # Material parameters for adaptive grid
   mum = muf*np.ones(n*m)
   obstacles = np.flatnonzero(insM.ravel(order='F')); nobstacles = np.size(obstacles)
   mum[obstacles] = mus; mum = np.reshape(mum,(n,m,1),order='F') # Put stuff back to matrix format

   # Find reference viscosity. TODO: its not efficient, consider vectorizing
   eigmin = np.inf*np.ones((n,m,1)); eigmax = np.zeros((n,m,1))
   for i1 in range(n):
       for i2 in range(m):
           for i3 in range(1):
              Finvlocal = np.array([[gridM.F[i1,i2,i3,1], -gridM.F[i1,i2,i3,2]], [-gridM.F[i1,i2,i3,2], gridM.F[i1,i2,i3,0]]])/gridM.J[i1,i2,i3]
              eiglocal = 2*mum[i1,i2,0]*np.linalg.eigvalsh(gridM.J[i1,i2,i3]*Finvlocal@Finvlocal)
              eigmin[i1,i2,i3] = min(eigmin[i1,i2,i3],np.min(eiglocal)); eigmax[i1,i2,i3] = max(eigmax[i1,i2,i3],np.max(eiglocal))
   eigmaxmax = np.max(eigmax); eigminmin = np.min(eigmin)
   StiffRatioM = eigmaxmax/eigminmin
   mu0m = 2/(1/eigminmin+1/eigmaxmax)

   # Constitutive law structure for adaptive grid
   const_lawM = SimpleNamespace(); const_lawM.mu = mun
   const_lawM.funct = dual_stokes # The function that evaluates the stokes law

   sigiM, SigM, gradpM, reslistM, vM = stokesDFPM( gridM, GradP, const_lawM, mu0m, obstacles, Tol, niter, waitB ) # Fixed point resolution
   #sigiM, SigM, gradpM, reslistM = stokesDCGM( gridM, GradP, const_lawN, mu0m, obstacles, Tol, niter, waitB ) # Conjugate Gradient resolution

   sigtotM = sigiM + SigM # Total correction stress, such that div(sigtot)=gradp
   epsiM = const_lawM.funct(const_lawM,sigtotM) # Velocity symmetric gradient (With Stokes, its equal to its gradient itself BTW)

   # Get back to velocity
   #vM = uFromEpsilon(epsiM,gridM) # TODO: Use Jacobian?
   #vM = uFromGrad(epsiM,gridM)
   ux = vM[:,:,:,0]; uy = vM[:,:,:,1]

   # Control stuff: get gradient back
   epsit = grad(vM,gridM)

   # Determine constant that nullifies velocity in the solid phase.
   # There cannot be rotational body motion because of periodicity
   uxl = ux.ravel(order='F'); uyl = uy.ravel(order='F')
   Vxs = np.sum(uxl[obstacles])/np.size(obstacles)
   Vys = np.sum(uyl[obstacles])/np.size(obstacles)
   ux = ux - Vxs
   uy = uy - Vys
   # Rem: in the Matlab code, uxl(~obstacles) applies ~ to the list of indices, which selects nothing (sum = 0). This is kept here.
   VxavM = 0./(gridM.nelems-np.size(obstacles)) - Vxs # Fluid mean velocity (x). # TODO: use Jacobian
   VyavM = 0./(gridM.nelems-np.size(obstacles)) - Vys # Fluid mean velocity (y)

   Unorm = np.sqrt(ux**2+uy**2)

   if figOutput:

      plt.figure()
      plt.pcolormesh(gridM.X[:,:,0],gridM.Y[:,:,0],ux[:,:,0],shading='auto',cmap=dmap); plt.title('U_x'); plt.colorbar()
      plt.axis('equal')
      plt.axis([gridM.xmin, gridM.xmax, gridM.ymin, gridM.ymax])

      plt.figure()
      plt.pcolormesh(gridM.X[:,:,0],gridM.Y[:,:,0],uy[:,:,0],shading='auto',cmap=dmap); plt.title('U_y'); plt.colorbar()
      plt.axis('equal')
      plt.axis([gridM.xmin, gridM.xmax, gridM.ymin, gridM.ymax])

      plt.figure()
      plt.pcolormesh(gridM.X[:,:,0],gridM.Y[:,:,0],Unorm[:,:,0],shading='auto',cmap=dmap); plt.title('||U||'); plt.colorbar()
      plt.axis('equal')
      plt.axis([gridM.xmin, gridM.xmax, gridM.ymin, gridM.ymax])

      plt.figure()
      plt.pcolormesh(gridM.X[:,:,0],gridM.Y[:,:,0],gradpM[:,:,0,0],shading='auto',cmap=dmap); plt.title('F_x'); plt.colorbar()
      plt.axis('equal')
      plt.axis([gridM.xmin, gridM.xmax, gridM.ymin, gridM.ymax])

      plt.figure()
      plt.pcolormesh(gridM.X[:,:,0],gridM.Y[:,:,0],gradpM[:,:,0,1],shading='auto',cmap=dmap); plt.title('F_y'); plt.colorbar()
      plt.axis('equal')
      plt.axis([gridM.xmin, gridM.xmax, gridM.ymin, gridM.ymax])

plt.show()
