# ------------------------------------------------------------------------------
# SaltyFFTbox -- Python translation of the original Matlab/Octave code
# Python translation generated with Claude (Anthropic AI assistant)
# Original authors: Cédric Bellis  <bellis@lma.cnrs-mrs.fr>
#                   Renaud Ferrier <renaud.ferrier@emse.fr>
# Copyright (c) 2024 Cédric Bellis and Renaud Ferrier -- MIT License (see LICENSE)
# If you use SaltyFFTbox for your research, please cite:
#   C. Bellis and R. Ferrier, https://hal.science/hal-04211416v2/
# ------------------------------------------------------------------------------

# Mesh enrichment and thermal computation. Inspired from : Meynard, J., Ibrahim, M., Monnier, A., Bornert, M., Castelier, E., Duguay, C., ... & Masson, R. (2022). Effective properties of an isotropic solid weakened by micro-cracks located at inter-granular boundaries. Journal of the Mechanics and Physics of Solids, 158, 104647.
# Run from the root folder of saltyfftbox_py (as for the Matlab version)

import os, sys
from types import SimpleNamespace
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.colors import ListedColormap
from scipy.ndimage import grey_dilation
plt.close('all')

for _root, _dirs, _files in os.walk('./Functions'): sys.path.insert(0,_root) # addpath(genpath('./Functions'))
sys.path.insert(0,'./physicalSolvers')                                         # addpath('./physicalSolvers')
from generateGrid import generateGrid
from Voronoi import Voronoi
from Spheres import Spheres
from fourierBlur import fourierBlur
from grad_nonsym import grad_nonsym
from blurNMove import blurNMove
from virtualconductivity_tensor import virtualconductivity_tensor
from LVEig23S import LVEig23S
from conductivity import conductivity
from expand import expand
from elasticityCG import elasticityCG
from elasticityCGM import elasticityCGM
from field_on_pts import field_on_pts
from pixelsInterpolation import pixelsInterpolation

## Parameters
n        = 2**8-1 # Grid width
m        = n    # Grid heigth
nseed    = 10   # Nb of Voronoi seed points
nspheres = 30   # Nb of spheres
Rmin     = .05  # Minimal sphere radius
Rmax     = .1   # Maximal sphere radius
plotfreq = 20    # Plotting frequency for the grid
batch    = 50e6 # Max size of a batch for computing the distance to closest interface. Decrease if you have a RAM overload

amax = 10; amin = 1 # Max and min densities
h0 = 1/np.sqrt(nseed) # Mean characteristic length of a Voronoi cell
w0 = h0/10

blurf        = 0       # Blur factor (size of Gaussian Filter in pixels). Should be relatively high because we sometimes have irregularities in the maps
nitpr        = 1000    # Max nb of iterations of the exterior iterative method
donttest     = False   # Flag to skip test on the MA residual (to use with nitpr=1)
tolMA        = 1e-2    # Tolerence for the Monge-Ampere equation.
deltaD       = .01      # Blur increment from which we start decreasing tolerance on MA. 0 to disable
hermite      = True    # If true, we use Hermite interpolation in Monge-Ampere. Else, Lagrange.

waitB        = True # Shall we display wait bars? (cause at some point theyre annoying)
figOutput    = True # Shall we display figures?

# Constitutive model parameters
kbulk  = 1
kcrack = .01
lendam = w0/10 # Interphase characteristic length.
Tol    = 1e-6 # Stopping criterion for physical computation
niter  = 1000 # Nb iterations physical computation

if figOutput: # Stuff for figures
   from matplotlib_colormap import inferno_data
   dmap = ListedColormap(inferno_data)
   plt.rcParams.update({'font.size':16,'font.family':'serif','font.serif':['Times New Roman','Times','DejaVu Serif']}) # set(gca,'FontSize',16,'FontName','Times')

   # Compute display frequency
   l1 = np.arange(0,n,plotfreq); l2 = np.arange(0,m,plotfreq)
   ltot = l1[:,None] + l2[None,:]*n
   ltot = ltot.ravel(order='F')
   redshape = (len(l1),len(l2))

# Build the grid
grid0 = generateGrid( n, m, 1, 1, 1, 1, .5 )

####
## Just a small extra structure that describes the rectangular geometry
bounds = SimpleNamespace()
bounds.xmin = 0; bounds.xmax = 1 # Unit square
bounds.ymin = 0; bounds.ymax = 1 #

np.random.seed(0) # Fix random seed (Rem: numpy's random numbers differ from Matlab's rng(0))

seeds = np.random.rand(nseed,2) # Randomly distribute the seeds
spheres = np.column_stack(( Rmin + (Rmax-Rmin)*np.random.rand(nspheres,1) , np.random.rand(nspheres,2) ))
first,distI = Voronoi( seeds, bounds, grid0, batch ) # Compute Voronoi tesselation
insP,distS = Spheres(spheres[:,0], spheres[:,1], spheres[:,2], grid0.X, grid0.Y) # Compute spheres

distT = np.maximum(distI,distS) # Composite distance

# Distance-based density
densitable = amin + (amax-amin) * np.exp( -distT**2/(2*w0**2) )

# Get interfaces indices
interBool = (distI.ravel(order='F')<lendam)&~insP.ravel(order='F') # Boolean indicator
interfaces = np.flatnonzero(interBool)
ninterfaces = np.setdiff1d(np.arange(n*m),interfaces)
ninterMask = np.reshape(~interBool,(n,m,1),order='F') # Same as ninterfaces, in grid format (for assignments)

# Gradient-based density
greylevel = interBool.astype(float); greylevel = np.reshape(greylevel,(n,m),order='F')
_ks = 1+int(np.floor(4*(n/(2**8-1))))
greyleveD = grey_dilation(greylevel,size=(_ks,_ks),mode='constant',cval=0.) # Dilated grey level (imdilate with strel('square',...))
interfacD = np.flatnonzero(greyleveD.ravel(order='F')>1e-6); ninterfacD = np.setdiff1d(np.arange(n*m),interfacD)

#greyleveB = fourierBlur(1-greyleveD,.5*n/(2**8-1)) # Smoothed field. TODO: better formula?
#greyleveB(ninterfacD) = 0
#greyleveB = fourierBlur(greyleveB,4*n/(2**8-1),greyleveD) # Smoothed field. TODO: better formula?
greyleveB = fourierBlur(greyleveD,2*n/(2**8-1)) # Smoothed field. TODO: better formula?
ggreyleve = grad_nonsym( greylevel, grid0 ) # Gradient of Grey levels
nggreylev = np.sqrt( ggreyleve[:,:,:,0]**2 + ggreyleve[:,:,:,1]**2 ) # Norm of Gradient of Grey levels
nggreylev[ninterMask] = 0 # nggreylev(ninterfaces) = 0
nggreylev = fourierBlur(nggreylev,2*n/(2**8-1)) # Smoothed gradient. TODO: better formula?

# Gradient of distance
gdistT  = grad_nonsym( distT,  grid0 ) #grad_nonsym( distT,  grid0 )
ggdistT = grad_nonsym( gdistT, grid0 )
nggdistT = np.sqrt( ggdistT[:,:,:,0,0]**2 + ggdistT[:,:,:,0,1]**2 + ggdistT[:,:,:,0,2]**2 +
                    ggdistT[:,:,:,1,0]**2 + ggdistT[:,:,:,1,1]**2 + ggdistT[:,:,:,1,2]**2 +
                    ggdistT[:,:,:,2,0]**2 + ggdistT[:,:,:,2,1]**2 + ggdistT[:,:,:,2,2]**2 )
#nggdistT = np.sqrt( ggdistT[:,:,:,0,0]**2 + ggdistT[:,:,:,1,1]**2 + ggdistT[:,:,:,2,2]**2 )
#nggdistT = np.abs( ggdistT[:,:,:,0,0] + ggdistT[:,:,:,1,1] + ggdistT[:,:,:,2,2] )
#nggdistT = np.sqrt( ggdistT[:,:,:,0,1]**2 + ggdistT[:,:,:,0,2]**2 + ggdistT[:,:,:,1,0]**2 + ggdistT[:,:,:,1,2]**2 + ggdistT[:,:,:,2,0]**2 + ggdistT[:,:,:,2,1]**2 )
nggdistT[ninterMask] = 0 # nggdistT(ninterfaces) = 0
nggdistT = fourierBlur(nggdistT,2*n/(2**8-1)) # Smoothed field. TODO: better formula?

colortable = first

# Move the mesh
#gridM,bluri,phi = blurNMove(grid0,densitable,tolMA,deltaD,blurf,amax,amin,nitpr,bounds,waitB,hermite) # Distance-based density
#gridM,bluri,phi = blurNMove(grid0,nggdistT,tolMA,deltaD,blurf,amax,amin,nitpr,bounds,waitB,hermite) # Gradient-based density
gridM,bluri,phi = blurNMove(grid0,greyleveB,tolMA,deltaD,blurf,amax,amin,nitpr,bounds,waitB,hermite) # Grey-based density

if figOutput:
   # Compute reduced grid: only some of the grid points, to make it actually readable
   xred = gridM.X.ravel(order='F')[ltot]; yred = gridM.Y.ravel(order='F')[ltot]
   xred = np.reshape(xred,redshape,order='F')
   yred = np.reshape(yred,redshape,order='F')

   # Plot Voronoi tesselation
   plt.figure()
   plt.pcolormesh(grid0.X[:,:,0],grid0.Y[:,:,0],colortable[:,:,0],shading='auto',cmap=dmap); plt.title('Microstructure'); plt.colorbar()
   plt.axis('equal')
   plt.axis([grid0.xmin, grid0.xmax, grid0.ymin, grid0.ymax])
   s = plt.scatter(seeds[:,0],seeds[:,1],1)

   # Plot cracks
   plt.figure()
   plt.pcolormesh(grid0.X[:,:,0],grid0.Y[:,:,0],1-greylevel,shading='auto',cmap='gray'); plt.title('Microstructure (alt)')
   plt.axis('equal')
   plt.axis([grid0.xmin, grid0.xmax, grid0.ymin, grid0.ymax])
   plt.clim([0, 1.3]) # To prevent the background from being white

   plt.figure()
   plt.pcolormesh(grid0.X[:,:,0],grid0.Y[:,:,0],1-greylevel,shading='auto',cmap='gray'); plt.title('microstructure with mapping')
   plt.axis('equal')
   plt.plot(xred,yred,color='#4DBEEE',linewidth=1.5)
   plt.plot(xred.T,yred.T,color='#D95319',linewidth=1.5)
   plt.axis([gridM.xmin, gridM.xmax, gridM.ymin, gridM.ymax])
   plt.clim([0, 1.3])

   # Plot distance map
   plt.figure()
   plt.pcolormesh(grid0.X[:,:,0],grid0.Y[:,:,0],distS[:,:,0],shading='auto',cmap=dmap); plt.title('Spheres Distance map'); plt.colorbar()
   plt.axis('equal')
   plt.axis([grid0.xmin, grid0.xmax, grid0.ymin, grid0.ymax])

   # Plot distance map
   plt.figure()
   plt.pcolormesh(grid0.X[:,:,0],grid0.Y[:,:,0],np.reshape(distI,(n,m),order='F'),shading='auto',cmap=dmap); plt.title('Voronoi Distance map'); plt.colorbar()
   plt.axis('equal')
   plt.axis([grid0.xmin, grid0.xmax, grid0.ymin, grid0.ymax])

   # Plot distance map
   plt.figure()
   plt.pcolormesh(grid0.X[:,:,0],grid0.Y[:,:,0],distT[:,:,0],shading='auto',cmap=dmap); plt.title('Full Distance map'); plt.colorbar()
   plt.axis('equal')
   plt.axis([grid0.xmin, grid0.xmax, grid0.ymin, grid0.ymax])

   # Plot blurred grey levels
   plt.figure()
   plt.pcolormesh(grid0.X[:,:,0],grid0.Y[:,:,0],greyleveB,shading='auto',cmap=dmap); plt.title('Blurred grey levels'); plt.colorbar()
   plt.axis('equal')
   plt.axis([grid0.xmin, grid0.xmax, grid0.ymin, grid0.ymax])

   # Plot density map
   plt.figure()
   plt.pcolormesh(grid0.X[:,:,0],grid0.Y[:,:,0],densitable[:,:,0],shading='auto',cmap=dmap); plt.title('Density map'); plt.colorbar()
   plt.axis('equal')
   plt.axis([grid0.xmin, grid0.xmax, grid0.ymin, grid0.ymax])

## Prepare thermal computation.
# Material parameters for morphed mesh
kv = kbulk*np.ones(n*m)
_,distancexy = Voronoi( seeds, bounds, gridM, batch )
insPM,_ = Spheres(spheres[:,0], spheres[:,1], spheres[:,2], gridM.X, gridM.Y) # Compute spheres

interfaces = np.flatnonzero((distancexy.ravel(order='F')<lendam)&~insPM.ravel(order='F')) # Points that are inside the interface.
kv[interfaces] = kcrack; kv = np.reshape(kv,(n,m,1),order='F') # Put stuff back to matrix format

Kvirt = virtualconductivity_tensor(kv,gridM) # Compute virtual tensor. This is helpful for getting its eigenvalues
eival = LVEig23S(Kvirt)
eimax = np.max(eival); eimin = np.min(eival)
CondRatioM = eimax/eimin
k0v = .5*(eimax+eimin)

# Structure for the law
cond_lawV = SimpleNamespace(); cond_lawV.k = kv
cond_lawV.funct = conductivity # The function that evaluates the elasticity law

# Material parameters for regular grid
kn = kbulk*np.ones(n*m)
interfaces = np.flatnonzero((distI.ravel(order='F')<lendam)&~insP.ravel(order='F'))
kn[interfaces] = kcrack; kn = np.reshape(kn,(n,m,1),order='F') # Put stuff back to matrix format

k0n = .5*(kbulk+kcrack) # Background material (simply via average)
CondRatio0 = kbulk/kcrack

# Constitutive law structures for regular grid
cond_lawN = SimpleNamespace(); cond_lawN.k = kn
cond_lawN.funct = conductivity # The function that evaluates the elasticity law

# Loading
EpsM = 0.015*np.array([1., 0., 0.])
epsM = expand(EpsM,grid0) # Homogeneous field on the grid

#if figOutput:
#   plt.figure()
#   plt.pcolormesh(grid0.X[:,:,0],grid0.Y[:,:,0],kn[:,:,0],shading='auto',cmap=dmap); plt.title('K on homogeneous grid'); plt.colorbar()
#   plt.axis('equal')
#   plt.axis([gridM.xmin, gridM.xmax, gridM.ymin, gridM.ymax])
#
#   plt.figure()
#   plt.pcolormesh(gridM.X[:,:,0],gridM.Y[:,:,0],kv[:,:,0],shading='auto',cmap=dmap); plt.title('K with mapping'); plt.colorbar()
#   plt.axis('equal')
#   plt.plot(xred,yred,color='#4DBEEE',linewidth=1.5)
#   plt.plot(xred.T,yred.T,color='#D95319',linewidth=1.5)
#   plt.axis([gridM.xmin, gridM.xmax, gridM.ymin, gridM.ymax])

# Computation on the homogeneous grid. Dont mind too much the name of the function `elasticityCG`
epsi0,errlist0 = elasticityCG( grid0, EpsM, cond_lawN, 0, k0n, Tol, niter, waitB )

# Compute energy
sigi0     = cond_lawN.funct(cond_lawN,epsi0+epsM)
locProd   = .5*(epsi0+epsM)*sigi0
locEnergy = locProd[:,:,:,0] + locProd[:,:,:,1] + locProd[:,:,:,2]
energy0   = np.sum(locEnergy)/grid0.nelems # Note: its actually the squared of the energy.

print('energy0 = %.15f' % energy0)

if figOutput:
   plt.figure()
   plt.semilogy(np.arange(1,len(errlist0)+1),errlist0,linewidth=3)
   plt.xlabel('n'); plt.ylabel('Iteration error')
   plt.legend(['Regular grid'])
   plt.gca().tick_params(labelsize=20) # set(gca,'FontSize',20,'FontName','Times')

   plt.figure()
   plt.pcolormesh(grid0.X[:,:,0],grid0.Y[:,:,0],np.sqrt(sigi0[:,:,0,0]**2+sigi0[:,:,0,1]**2),shading='auto',cmap=dmap); plt.colorbar()
   plt.title(r'$\|j\|$ on homogenous grid')
   plt.axis('equal')

# Computation on the adaptive grid
epsiM,errlistAdapt = elasticityCGM( gridM, EpsM, cond_lawV, 0, k0v, Tol, niter, waitB )

## DEBUG. Both computations should be more or less equivalent (up to a preconditionner)
#cond_lawVV = SimpleNamespace(); cond_lawVV.k = Kvirt
#cond_lawVV.funct = conductivity # The function that evaluates the elasticity law
#epsiM,errlistAdapt = elasticityCG( gridM, EpsM, cond_lawVV, 0, k0v, Tol, niter, waitB )

# Compute energy
sigiM       = cond_lawV.funct(cond_lawV,epsiM+epsM)
locProd     = .5*(epsiM+epsM)*sigiM
locEnergy   = locProd[:,:,:,0] + locProd[:,:,:,1] + locProd[:,:,:,2]
energyAdapt = np.sum(locEnergy.ravel(order='F')*gridM.J.ravel(order='F'))/grid0.nelems

print('energyAdapt = %.15f' % energyAdapt)

if figOutput:
   plt.figure()
   plt.semilogy(np.arange(1,len(errlistAdapt)+1),errlistAdapt,linewidth=3)
   plt.xlabel('n'); plt.ylabel('Iteration error')
   plt.legend(['Adapted grid'])
   plt.gca().tick_params(labelsize=20) # set(gca,'FontSize',20,'FontName','Times')

   plt.figure()
   plt.pcolormesh(gridM.X[:,:,0],gridM.Y[:,:,0],np.sqrt(sigiM[:,:,0,0]**2+sigiM[:,:,0,1]**2),shading='auto',cmap=dmap); plt.colorbar()
   plt.title(r'$\|j\|$ with mapping')
   plt.axis('equal')

   # Circles
   R = .04; Xc = .75; Yc = .62
   thl = np.arange(0,2*np.pi+0.1+1e-12,0.1)
   xli = R*np.cos(thl)+Xc+1/(2*n); yli = R*np.sin(thl)+Yc+1/(2*m)
   Xc1 = .325; Yc1 = .825
   xli1 = R*np.cos(thl)+Xc1+1/(2*n); yli1 = R*np.sin(thl)+Yc1+1/(2*m)
   Xc2 = .09; Yc2 = .43
   xli2 = R*np.cos(thl)+Xc2+1/(2*n); yli2 = R*np.sin(thl)+Yc2+1/(2*m)
   Xc3 = .96; Yc3 = .22
   xli3 = R*np.cos(thl)+Xc3+1/(2*n); yli3 = R*np.sin(thl)+Yc3+1/(2*m)
   Xc4 = .26; Yc4 = .24
   xli4 = R*np.cos(thl)+Xc4+1/(2*n); yli4 = R*np.sin(thl)+Yc4+1/(2*m)
   Xc5 = .37; Yc5 = .695
   xli5 = R*np.cos(thl)+Xc5+1/(2*n); yli5 = R*np.sin(thl)+Yc5+1/(2*m)

   if False:
      # Colorbar bounds
      emin = min( np.min(epsiM[:,:,0,0]), np.min(epsi0[:,:,0,0]))
      emax = max( np.max(epsiM[:,:,0,0]), np.max(epsi0[:,:,0,0]))

      plt.figure()
      plt.pcolormesh(grid0.X[:,:,0],grid0.Y[:,:,0],epsi0[:,:,0,0],shading='auto',cmap=dmap); plt.title('$e_1$ on homogenous grid'); plt.colorbar()
      plt.axis('equal'); plt.clim([emin, emax])
      plt.plot(xli,yli,color='white',linewidth=2)

      plt.figure()
      plt.pcolormesh(gridM.X[:,:,0],gridM.Y[:,:,0],epsiM[:,:,0,0],shading='auto',cmap=dmap); plt.title('$e_1$ with mapping'); plt.colorbar()
      plt.axis('equal'); plt.clim([emin, emax])
      plt.plot(xli,yli,color='white',linewidth=2)

      plt.figure()
      plt.pcolormesh(grid0.X[:,:,0],grid0.Y[:,:,0],epsi0[:,:,0,0],shading='auto',cmap=dmap); plt.title('$e_1$ on homogenous grid'); plt.colorbar()
      plt.axis('equal'); plt.clim([emin, emax])
      plt.plot(xli,yli,color='white',linewidth=30)
      plt.axis([Xc-1.1*R, Xc+1.1*R, Yc-1.1*R, Yc+1.1*R])

      plt.figure()
      plt.pcolormesh(gridM.X[:,:,0],gridM.Y[:,:,0],epsiM[:,:,0,0],shading='auto',cmap=dmap); plt.title('$e_1$ with mapping'); plt.colorbar()
      plt.axis('equal'); plt.clim([emin, emax])
      plt.plot(xli,yli,color='white',linewidth=30)
      plt.axis([Xc-1.1*R, Xc+1.1*R, Yc-1.1*R, Yc+1.1*R])

   sigi0N = np.sqrt(sigi0[:,:,0,0]**2+sigi0[:,:,0,1]**2)
   sigiMN = np.sqrt(sigiM[:,:,0,0]**2+sigiM[:,:,0,1]**2)

   # Colorbar bounds
   smin = min( np.min(sigi0N), np.min(sigi0N))
   smax = max( np.max(sigiMN), np.max(sigiMN))

   if False:
      plt.figure()
      plt.pcolormesh(grid0.X[:,:,0],grid0.Y[:,:,0],sigi0N,shading='auto',cmap=dmap); plt.colorbar()
      plt.title(r'$\|j\|$ on homogenous grid')
      plt.axis('equal'); plt.clim([smin, smax])
      plt.plot(xli,yli,color='white',linewidth=2)
      plt.plot(xli1,yli1,color='white',linewidth=2)
      plt.plot(xli2,yli2,color='white',linewidth=2)
      plt.plot(xli3,yli3,color='white',linewidth=2)
      plt.plot(xli4,yli4,color='white',linewidth=2)
      plt.plot(xli5,yli5,color='white',linewidth=2)

      plt.figure()
      plt.pcolormesh(gridM.X[:,:,0],gridM.Y[:,:,0],sigiMN,shading='auto',cmap=dmap); plt.colorbar()
      plt.title(r'$\|j\|$ with mapping')
      plt.axis('equal'); plt.clim([smin, smax])
      plt.plot(xli,yli,color='white',linewidth=2)
      plt.plot(xli1,yli1,color='white',linewidth=2)
      plt.plot(xli2,yli2,color='white',linewidth=2)
      plt.plot(xli3,yli3,color='white',linewidth=2)
      plt.plot(xli4,yli4,color='white',linewidth=2)
      plt.plot(xli5,yli5,color='white',linewidth=2)

      ###

      plt.figure()
      plt.pcolormesh(grid0.X[:,:,0],grid0.Y[:,:,0],sigi0N,shading='auto',cmap=dmap); plt.colorbar()
      plt.title(r'$\|j\|$ on homogenous grid')
      plt.axis('equal'); plt.clim([smin, smax])
      plt.plot(xli,yli,color='white',linewidth=30)
      plt.axis([Xc-1.1*R, Xc+1.1*R, Yc-1.1*R, Yc+1.1*R])

      plt.figure()
      plt.pcolormesh(grid0.X[:,:,0],grid0.Y[:,:,0],sigi0N,shading='auto',cmap=dmap); plt.colorbar()
      plt.title(r'$\|j\|$ on homogenous grid')
      plt.axis('equal'); plt.clim([smin, smax])
      plt.plot(xli1,yli1,color='white',linewidth=30)
      plt.axis([Xc1-1.1*R, Xc1+1.1*R, Yc1-1.1*R, Yc1+1.1*R])

      plt.figure()
      plt.pcolormesh(grid0.X[:,:,0],grid0.Y[:,:,0],sigi0N,shading='auto',cmap=dmap); plt.colorbar()
      plt.title(r'$\|j\|$ on homogenous grid')
      plt.axis('equal'); plt.clim([smin, smax])
      plt.plot(xli2,yli2,color='white',linewidth=30)
      plt.axis([Xc2-1.1*R, Xc2+1.1*R, Yc2-1.1*R, Yc2+1.1*R])

      plt.figure()
      plt.pcolormesh(grid0.X[:,:,0],grid0.Y[:,:,0],sigi0N,shading='auto',cmap=dmap); plt.colorbar()
      plt.title(r'$\|j\|$ on homogenous grid')
      plt.axis('equal'); plt.clim([smin, smax])
      plt.plot(xli3,yli3,color='white',linewidth=30)
      plt.axis([Xc3-1.1*R, Xc3+1.1*R, Yc3-1.1*R, Yc3+1.1*R])

      plt.figure()
      plt.pcolormesh(grid0.X[:,:,0],grid0.Y[:,:,0],sigi0N,shading='auto',cmap=dmap); plt.colorbar()
      plt.title(r'$\|j\|$ on homogenous grid')
      plt.axis('equal'); plt.clim([smin, smax])
      plt.plot(xli4,yli4,color='white',linewidth=30)
      plt.axis([Xc4-1.1*R, Xc4+1.1*R, Yc4-1.1*R, Yc4+1.1*R])

      plt.figure()
      plt.pcolormesh(grid0.X[:,:,0],grid0.Y[:,:,0],sigi0N,shading='auto',cmap=dmap); plt.colorbar()
      plt.title(r'$\|j\|$ on homogenous grid')
      plt.axis('equal'); plt.clim([smin, smax])
      plt.plot(xli5,yli5,color='white',linewidth=30)
      plt.axis([Xc5-1.1*R, Xc5+1.1*R, Yc5-1.1*R, Yc5+1.1*R])

      ###

      plt.figure()
      plt.pcolormesh(gridM.X[:,:,0],gridM.Y[:,:,0],sigiMN,shading='auto',cmap=dmap); plt.colorbar()
      plt.title(r'$\|j\|$ with mapping')
      plt.axis('equal'); plt.clim([smin, smax])
      plt.plot(xli,yli,color='white',linewidth=30)
      plt.axis([Xc-1.1*R, Xc+1.1*R, Yc-1.1*R, Yc+1.1*R])

      plt.figure()
      plt.pcolormesh(gridM.X[:,:,0],gridM.Y[:,:,0],sigiMN,shading='auto',cmap=dmap); plt.colorbar()
      plt.title(r'$\|j\|$ with mapping')
      plt.axis('equal'); plt.clim([smin, smax])
      plt.plot(xli1,yli1,color='white',linewidth=30)
      plt.axis([Xc1-1.1*R, Xc1+1.1*R, Yc1-1.1*R, Yc1+1.1*R])

      plt.figure()
      plt.pcolormesh(gridM.X[:,:,0],gridM.Y[:,:,0],sigiMN,shading='auto',cmap=dmap); plt.colorbar()
      plt.title(r'$\|j\|$ with mapping')
      plt.axis('equal'); plt.clim([smin, smax])
      plt.plot(xli2,yli2,color='white',linewidth=30)
      plt.axis([Xc2-1.1*R, Xc2+1.1*R, Yc2-1.1*R, Yc2+1.1*R])

      plt.figure()
      plt.pcolormesh(gridM.X[:,:,0],gridM.Y[:,:,0],sigiMN,shading='auto',cmap=dmap); plt.colorbar()
      plt.title(r'$\|j\|$ with mapping')
      plt.axis('equal'); plt.clim([smin, smax])
      plt.plot(xli3,yli3,color='white',linewidth=30)
      plt.axis([Xc3-1.1*R, Xc3+1.1*R, Yc3-1.1*R, Yc3+1.1*R])

      plt.figure()
      plt.pcolormesh(gridM.X[:,:,0],gridM.Y[:,:,0],sigiMN,shading='auto',cmap=dmap); plt.colorbar()
      plt.title(r'$\|j\|$ with mapping')
      plt.axis('equal'); plt.clim([smin, smax])
      plt.plot(xli4,yli4,color='white',linewidth=30)
      plt.axis([Xc4-1.1*R, Xc4+1.1*R, Yc4-1.1*R, Yc4+1.1*R])

      plt.figure()
      plt.pcolormesh(gridM.X[:,:,0],gridM.Y[:,:,0],sigiMN,shading='auto',cmap=dmap); plt.colorbar()
      plt.title(r'$\|j\|$ with mapping')
      plt.axis('equal'); plt.clim([smin, smax])
      plt.plot(xli5,yli5,color='white',linewidth=30)
      plt.axis([Xc5-1.1*R, Xc5+1.1*R, Yc5-1.1*R, Yc5+1.1*R])

   if False:
      # Plot the flux on a line
      #x1 = 0.744; x2 = 0.744; lx = x2-x1
      x1 = 0.7438;  x2 = 0.750; lx = x2-x1
      y1 = 0.61265; y2 = 0.595; ly = y2-y1
      npt = 200
      ptsSet = SimpleNamespace()
      ptsSet.X = x1 + lx/npt*np.arange(npt+1) #x1*np.ones(npt+1)
      ptsSet.Y = y1 + ly/npt*np.arange(npt+1)
      s = np.sqrt( (ptsSet.X-x1)**2 + (ptsSet.Y-y1)**2 ) # Abscissa on the line
      sigM1D = field_on_pts( grid0, phi, bounds, ptsSet, sigiMN, False )
      sig01D = pixelsInterpolation( grid0, ptsSet, sigi0N, bounds, True )

      #np.savetxt('jonline.csv',np.column_stack((s,sig01D,sigM1D)),delimiter=',')

      plt.figure()
      plt.plot(s,sig01D,linewidth=3,color='black')
      plt.plot(s,sigM1D,linewidth=3,color='red')
      plt.xlabel('s'); plt.ylabel('||j||')
      plt.legend(['Regular grid','Adaptive grid'])

      plt.figure()
      plt.pcolormesh(grid0.X[:,:,0],grid0.Y[:,:,0],sigi0N,shading='auto',cmap=dmap); plt.colorbar()
      plt.title(r'$\|j\|$ on homogenous grid')
      plt.axis('equal'); plt.clim([smin, smax])
      plt.plot(xli,yli,color='white',linewidth=30)
      plt.plot(ptsSet.X,ptsSet.Y,color='white',linewidth=2)
      plt.axis([Xc-1.1*R, Xc+1.1*R, Yc-1.1*R, Yc+1.1*R])

      plt.figure()
      plt.pcolormesh(gridM.X[:,:,0],gridM.Y[:,:,0],sigiMN,shading='auto',cmap=dmap); plt.colorbar()
      plt.title(r'$\|j\|$ with mapping')
      plt.axis('equal'); plt.clim([smin, smax])
      plt.plot(xli,yli,color='white',linewidth=30)
      plt.plot(ptsSet.X,ptsSet.Y,color='white',linewidth=2)
      plt.axis([Xc-1.1*R, Xc+1.1*R, Yc-1.1*R, Yc+1.1*R])

   plt.show()
