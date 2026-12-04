# ------------------------------------------------------------------------------
# SaltyFFTbox -- Python translation of the original Matlab/Octave code
# Python translation generated with Claude (Anthropic AI assistant)
# Original authors: Cédric Bellis  <bellis@lma.cnrs-mrs.fr>
#                   Renaud Ferrier <renaud.ferrier@emse.fr>
# Copyright (c) 2024 Cédric Bellis and Renaud Ferrier -- MIT License (see LICENSE)
# If you use SaltyFFTbox for your research, please cite:
#   C. Bellis and R. Ferrier, https://hal.science/hal-04211416v2/
# ------------------------------------------------------------------------------

# Mesh enrichment at the edges of a 3D Voronoi tesselation
# Run from the root folder of saltyfftbox_py (as for the Matlab version)

import os, sys
from types import SimpleNamespace
import numpy as np
import scipy.io
import matplotlib
import matplotlib.pyplot as plt
from matplotlib.colors import ListedColormap
plt.close('all')

for _root, _dirs, _files in os.walk('./Functions'): sys.path.insert(0,_root) # addpath(genpath('./Functions'))
sys.path.insert(0,'./physicalSolvers')                                         # addpath('./physicalSolvers')
from generateGrid import generateGrid
from Voronoi import Voronoi
from blurNMove import blurNMove
from visu_3D_regular import visu_3D_regular
from visu_3D_adaptive import visu_3D_adaptive
from expand import expand
from elasticity import elasticity
from elastodamage_nonlocal import elastodamage_nonlocal
from elasticityCG import elasticityCG
from elasticityCGM import elasticityCGM
from elastodamaFP import elastodamaFP
from elastodamaFPM import elastodamaFPM

## Parameters
n1       = 2**6-1 # Grid width
n2       = n1    # Grid heigth
n3       = n1    # Grid depth
nseed    = 10    # Nb of Voronoi seed points
batch    = 7e6   # Max size of a batch for computing the distance to closest interface. Decrease if you have a RAM overload

amax = 20; amin = 1 # Max and min densities
h0 = 1/nseed**(1/3) # Mean characteristic length of a Voronoi cell
w0 = h0/20

blurf      = 0     # Blur factor (size of Gaussian Filter in pixels).
nitpr      = 100   # Max nb of iterations of the exterior iterative method
donttest   = False # Flag to skip test on the MA residual (to use with nitpr=1)
tolMA      = 1e-2  # Tolerence for the Monge-Ampere equation.
deltaD     = .01     # Blur increment from which we start decreasing tolerance on MA. 0 to disable
hermite    = True  # If true, we use Hermite interpolation in Monge-Ampere. Else, Lagrange.

computeElas0 = True # Shall we do the elastic computation on the regular mesh?
computeElasM = True # Shall we do the elastic computation on the morphed mesh?
computeDama0 = False # Shall we do the elasto-damage computation on the regular mesh?
computeDamaM = False # Shall we do the elasto-damage computation on the morphed mesh?
waitB        = True # Shall we display waitbars?
figOutput    = True # Shall we display figures?
ntimes       = 10    # Nb of time steps (for nonlinear)

E0     = 400.  #
nu0    = 0.3  # Elastic Coefficients in the grains
Em     = 40.   #
num    = 0.2  # Elastic Coefficients in the interphases
lendam = w0/5 # Interphase characteristic length.
Gc0    = 1e10 # Anelastic coefficients in the grains
Gcm    = 3e-3 # Anelastic coefficients at the interfaces J.mm^{-2}
Tol    = 1e-6 # Stopping criterion for mechanical computation
niter  = 1000 # Nb iterations mechanical computation

if figOutput: # Stuff for figures
   from matplotlib_colormap import inferno_data
   dmap = ListedColormap(inferno_data,name='inferno_data')
   if 'inferno_data' not in matplotlib.colormaps: matplotlib.colormaps.register(dmap) # (needed by plt.set_cmap, i.e. Matlab colormap)
   plt.rcParams.update({'font.size':16,'font.family':'serif','font.serif':['Times New Roman','Times','DejaVu Serif']}) # set(gca,'FontSize',16,'FontName','Times')

   slices     = np.array([[ 1,0 ], [ 2,0 ], [ 3,0 ], [ 1,1 ], [ 2,1 ], [ 3,1 ]]) # All the slices to create a cube
   viewangles = [150, 30]

   def colorbar3D(field,cmap): # colorbar() for the 3D slices (which are drawn with explicit face colors)
      plt.colorbar(plt.cm.ScalarMappable(norm=plt.Normalize(np.min(field),np.max(field)),cmap=cmap),ax=plt.gca())

# Build the grid
grid0 = generateGrid( n1, n2, n3, 1, 1, 1, .5 )

## Just a small extra structure that describes the rectangular geometry
bounds = SimpleNamespace()
bounds.xmin = 0; bounds.xmax = 1 #
bounds.ymin = 0; bounds.ymax = 1 # Unit cube
bounds.zmin = 0; bounds.zmax = 1 #

## Generation of tesselation
np.random.seed(0) # Fix random seed (Rem: numpy's random numbers differ from Matlab's rng(0))
seeds = np.random.rand(nseed,3) # Randomly distribute the seeds

first,distI = Voronoi( seeds, bounds, grid0, batch ) # Compute Voronoi tesselation
densitable  = amin + (amax-amin) * np.exp( -distI**2/(2*w0**2) )
densitableN = densitable*(np.sum(1/densitable)/(n1*n2*n3)) # Normalize
colortable = first

if figOutput:

   plt.figure(); plt.gcf().add_subplot(projection='3d')
   plt.set_cmap(dmap)
   visu_3D_regular( grid0, bounds, colortable, slices, True )
   plt.gca().set_xlabel('X'); plt.gca().set_ylabel('Y'); plt.gca().set_zlabel('Z')
   colorbar3D(colortable,dmap)
   plt.title('Voronoi 3D')
   plt.gca().set_aspect('equal')
   plt.gca().view_init(elev=viewangles[1],azim=viewangles[0])

   plt.figure(); plt.gcf().add_subplot(projection='3d')
   plt.set_cmap('gray')
   visu_3D_regular( grid0, bounds, np.reshape(distI>=lendam,(n1,n2,n3)).astype(float), slices, True )
   plt.gca().set_xlabel('X'); plt.gca().set_ylabel('Y'); plt.gca().set_zlabel('Z')
   # caxis([0 1.3]): To prevent the background from being white (not applicable to these face colors)
   plt.title('Voronoi 3D (alternative)')
   plt.gca().set_aspect('equal')
   plt.gca().view_init(elev=viewangles[1],azim=viewangles[0])

   plt.figure(); plt.gcf().add_subplot(projection='3d')
   plt.set_cmap(dmap)
   visu_3D_regular( grid0, bounds, distI, slices, True )
   plt.gca().set_xlabel('X'); plt.gca().set_ylabel('Y'); plt.gca().set_zlabel('Z')
   colorbar3D(distI,dmap)
   plt.title('Distance function')
   plt.gca().set_aspect('equal')
   plt.gca().view_init(elev=viewangles[1],azim=viewangles[0])

   plt.figure(); plt.gcf().add_subplot(projection='3d')
   plt.set_cmap(dmap)
   visu_3D_regular( grid0, bounds, densitableN, slices, False )
   plt.gca().set_xlabel('X'); plt.gca().set_ylabel('Y'); plt.gca().set_zlabel('Z')
   colorbar3D(densitableN,dmap)
   plt.title('Target density (with normalization)')
   plt.gca().set_aspect('equal')
   plt.gca().view_init(elev=viewangles[1],azim=viewangles[0])

# Move the mesh
gridM,bluri,phi = blurNMove(grid0,densitable,tolMA,deltaD,blurf,amax,amin,nitpr,bounds,waitB,hermite)
firstv,distIv = Voronoi( seeds, bounds, gridM, batch )

if figOutput:

   epsi = 1e-1
   axislist = [gridM.xmin-epsi, gridM.xmax+epsi, gridM.ymin-epsi, gridM.ymax+epsi, gridM.zmin-epsi, gridM.zmax+epsi]

   # Display deformed grid
   plt.figure(); plt.gcf().add_subplot(projection='3d')
   plt.set_cmap('gray') # caxis([0 1.3]): To prevent the background from being white (not applicable to these face colors)
   #visu_3D_adaptive( grid0, phi, bounds, firstv, slices, True, True )
   visu_3D_adaptive( grid0, phi, bounds, np.reshape(distI>=lendam,(n1,n2,n3)).astype(float), slices, 2, True )
   plt.gca().set_aspect('equal'); plt.gca().set_xlim(axislist[0:2]); plt.gca().set_ylim(axislist[2:4]); plt.gca().set_zlim(axislist[4:6])
   plt.gca().set_xlabel('X'); plt.gca().set_ylabel('Y'); plt.gca().set_zlabel('Z')
   plt.title('Adapted grid using Monge-Ampere equation')
   plt.gca().view_init(elev=viewangles[1],azim=viewangles[0])

####
## Prepare mechanical computations
EpsM = 0.015*np.array([1., -.5, -.5, 0., 0., 0.]) # Mean strain
epsM = expand(EpsM,grid0) # Homogeneous field on the grid

lam0 = nu0*E0/((1+nu0)*(1-2*nu0))
mu0  = E0/(2*(1+nu0))
lamm = num*Em/((1+num)*(1-2*num))
mum  = Em/(2*(1+num))

# Material parameters for regular grid
lambdan = lam0*np.ones(grid0.nelems); mun = mu0*np.ones(grid0.nelems); Gcn = Gc0*np.ones(grid0.nelems)
interfaces = np.flatnonzero(distI.ravel(order='F')<lendam)
lambdan[interfaces] = lamm; mun[interfaces] = mum; Gcn[interfaces] = Gcm # Interface properties
lambdan = np.reshape(lambdan,(n1,n2,n3),order='F') # Put stuff back to matrix format
mun     = np.reshape(mun,(n1,n2,n3),order='F')
Gcn     = np.reshape(Gcn,(n1,n2,n3),order='F')

cmask0 = np.zeros(n1*n2*n3); cmask0[interfaces] = 1; cmask0 = np.reshape(cmask0,(n1,n2,n3),order='F') # This is the indicative function of the interfaces

# Constitutive law structures for regular grid
elas_lawN = SimpleNamespace() # Elasticity
elas_lawN.lambda_ = lambdan; elas_lawN.mu = mun
elas_lawN.funct = elasticity # The function that evaluates the elasticity law

dama_lawN = SimpleNamespace() # Damage
dama_lawN.elas = elas_lawN # Describes the elasticity part
dama_lawN.Gc = Gcn; dama_lawN.lendam = lendam
dama_lawN.cmask = cmask0
dama_lawN.restif = 1e-2 # Residual stiffness.
dama_lawN.funct = elastodamage_nonlocal

# Background material (regular grid)
lambda0n = 0.; mu0n = .5*(mu0+mum) # Background material (simply via average)

# Material parameters for adaptive grid
lambdav = lam0*np.ones(gridM.nelems); muv = mu0*np.ones(gridM.nelems); Gcv = Gc0*np.ones(grid0.nelems)
interfaces = np.flatnonzero(distIv.ravel(order='F')<lendam)
lambdav[interfaces] = lamm; muv[interfaces] = mum; Gcv[interfaces] = Gcm # Interface properties
lambdav = np.reshape(lambdav,(n1,n2,n3),order='F') # Put stuff back to matrix format
muv     = np.reshape(muv,(n1,n2,n3),order='F')
Gcv     = np.reshape(Gcv,(n1,n2,n3),order='F')

cmaskM = np.zeros(n1*n2*n3); cmaskM[interfaces] = 1; cmaskM = np.reshape(cmaskM,(n1,n2,n3),order='F') # This is the indicative function of the interfaces

# Constitutive law structures for adaptive grid
elas_lawV = SimpleNamespace() # Elasticity
elas_lawV.lambda_ = lambdav; elas_lawV.mu = muv
elas_lawV.funct = elasticity # The function that evaluates the elasticity law

dama_lawV = SimpleNamespace() # Damage
dama_lawV.elas = elas_lawV # Describes the elasticity part
dama_lawV.Gc = Gcv; dama_lawV.lendam = lendam
dama_lawV.cmask = cmaskM
dama_lawV.restif = 1e-2 # Residual stiffness.
dama_lawV.funct = elastodamage_nonlocal

# Determine background material (ie. preconditioner). This is empirical and apparenly seems to potentially work.
lambda0v = 0. # Apparently it works...

eigmin=np.inf*np.ones((n1,n2,n3)); eigmax=np.zeros((n1,n2,n3))
for i1 in range(n1):
    for i2 in range(n2):
        for i3 in range(n3): # TODO: omg this is terribly inefficient \o/
           Floc = np.array([[ gridM.F[i1,i2,i3,0], gridM.F[i1,i2,i3,3], gridM.F[i1,i2,i3,4] ],
                            [ gridM.F[i1,i2,i3,3], gridM.F[i1,i2,i3,1], gridM.F[i1,i2,i3,5] ],
                            [ gridM.F[i1,i2,i3,4], gridM.F[i1,i2,i3,5], gridM.F[i1,i2,i3,2] ]])
           Finvlocal = np.linalg.inv(Floc)
           eiglocal = np.linalg.eigvalsh(2*muv[i1,i2,0]*gridM.J[i1,i2,i3]*Finvlocal@Finvlocal) # (Matlab: muv(i1,i2))
           eigmin[i1,i2,i3] = min(eigmin[i1,i2,i3],np.min(eiglocal))
           eigmax[i1,i2,i3] = max(eigmax[i1,i2,i3],np.max(eiglocal))
mu0v = (np.min(eigmin)+np.max(eigmax))/2

Edisn = mun*(3*lambdan+2*mun)/(lambdan+mun) # Young modulus on regular mesh (just for displaying)
Edisv = muv*(3*lambdav+2*muv)/(lambdav+muv)

Emeann = np.sum(Edisn)/grid0.nelems          # Check they're converging towards the same value
Emeanv = np.sum(Edisv.ravel(order='F')*gridM.J.ravel(order='F'))/gridM.nelems #

if figOutput:

   plt.figure(); plt.gcf().add_subplot(projection='3d')
   plt.set_cmap(dmap)
   visu_3D_regular( grid0, bounds, Edisn, slices, True )
   plt.gca().set_xlabel('X'); plt.gca().set_ylabel('Y'); plt.gca().set_zlabel('Z')
   colorbar3D(Edisn,dmap)
   plt.title('Young Modulus on homogenous grid')
   plt.gca().set_aspect('equal')
   plt.gca().view_init(elev=viewangles[1],azim=viewangles[0])

   # Display deformed grid
   plt.figure(); plt.gcf().add_subplot(projection='3d')
   plt.set_cmap(dmap)
   visu_3D_adaptive( grid0, phi, bounds, Edisv, slices, False, True )
   colorbar3D(Edisv,dmap)
   plt.gca().set_aspect('equal'); plt.gca().set_xlim(axislist[0:2]); plt.gca().set_ylim(axislist[2:4]); plt.gca().set_zlim(axislist[4:6])
   plt.gca().set_xlabel('X'); plt.gca().set_ylabel('Y'); plt.gca().set_zlabel('Z')
   plt.title('Young Modulus on adaptive grid')
   plt.gca().view_init(elev=viewangles[1],azim=viewangles[0])

####
## Mechanical computations.
if computeElas0:
   epsi,errlist0 = elasticityCG( grid0, EpsM, elas_lawN, lambda0n, mu0n, Tol, niter, waitB )

   # Compute elastic energy
   sigi      = elasticity(elas_lawN,epsi+epsM)
   locProd   = .5*(epsi+epsM)*sigi
   locEnergy = (locProd[:,:,:,0] + locProd[:,:,:,1] + locProd[:,:,:,2]
               + 2*locProd[:,:,:,3] + 2*locProd[:,:,:,4] + 2*locProd[:,:,:,5])
   energy0   = np.sum(locEnergy)/grid0.nelems

   print('energy0 = %.15f' % energy0)

   if figOutput:
      plt.figure()
      plt.semilogy(np.arange(1,len(errlist0)+1),errlist0,linewidth=3)
      plt.xlabel('n'); plt.ylabel('Iteration error')
      plt.legend(['Regular grid'])
      plt.gca().tick_params(labelsize=20) # set(gca,'FontSize',20,'FontName','Times')

      plt.figure(); plt.gcf().add_subplot(projection='3d')
      plt.set_cmap(dmap)
      visu_3D_regular( grid0, bounds, epsi[:,:,:,0], slices, False )
      plt.gca().set_xlabel('X'); plt.gca().set_ylabel('Y'); plt.gca().set_zlabel('Z')
      colorbar3D(epsi[:,:,:,0],dmap)
      plt.title(r'$\varepsilon_{11}$ on homogenous grid')
      plt.gca().set_aspect('equal')
      plt.gca().view_init(elev=viewangles[1],azim=viewangles[0])

if computeElasM:
   epsi,errlistAdapt = elasticityCGM( gridM, EpsM, elas_lawV, lambda0v, mu0v, Tol, niter, waitB )

   # Compute elastic energy
   sigi        = elasticity(elas_lawV,epsi+epsM)
   locProd     = .5*(epsi+epsM)*sigi
   locEnergy   = (locProd[:,:,:,0] + locProd[:,:,:,1] + locProd[:,:,:,2]
                 + 2*locProd[:,:,:,3] + 2*locProd[:,:,:,4] + 2*locProd[:,:,:,5])
   energyAdapt = np.sum(locEnergy.ravel(order='F')*gridM.J.ravel(order='F'))/gridM.nelems

   print('energyAdapt = %.15f' % energyAdapt)

   if figOutput:
      plt.figure()
      plt.semilogy(np.arange(1,len(errlistAdapt)+1),errlistAdapt,linewidth=3)
      plt.xlabel('n'); plt.ylabel('Iteration error')
      plt.legend(['Adaptive grid'])
      plt.gca().tick_params(labelsize=20) # set(gca,'FontSize',20,'FontName','Times')

      # Display deformed grid
      plt.figure(); plt.gcf().add_subplot(projection='3d')
      plt.set_cmap(dmap)
      visu_3D_adaptive( grid0, phi, bounds, epsi[:,:,:,0], slices, False, False )
      colorbar3D(epsi[:,:,:,0],dmap)
      plt.gca().set_aspect('equal'); plt.gca().set_xlim(axislist[0:2]); plt.gca().set_ylim(axislist[2:4]); plt.gca().set_zlim(axislist[4:6])
      plt.gca().set_xlabel('X'); plt.gca().set_ylabel('Y'); plt.gca().set_zlabel('Z')
      plt.title(r'$\varepsilon_{11}$ on adaptive grid')
      plt.gca().view_init(elev=viewangles[1],azim=viewangles[0])

if computeDama0:

   # Compute the convolution kernel
   Xi2 = grid0.K1**2 + grid0.K2**2 + grid0.K3**2
   kernel = np.exp( -lendam**2*Xi2/2 ) # Convolution kernel. TODO: maybe a factor to add in the exponential...
   dama_lawN.kernel = kernel

   # Constant Newton-Krylov computation
   epsi0,sigi0,dama0,errlist0,damaAvHist0,sigAvHist0,storedEnergy0,lastres0 = \
       elastodamaFP( grid0, EpsM, dama_lawN, lambda0n, mu0n, Tol, niter, ntimes, waitB, 1, [10] )

   # Save stuff
   epst0 = epsi0+epsM
   scipy.io.savemat("elastodamaFP.mat",{"epst0":epst0,"sigi0":sigi0,"sigAvHist0":sigAvHist0,"storedEnergy0":storedEnergy0,"grid0":vars(grid0),"EpsM":EpsM,"lastres0":lastres0,"errlist0":errlist0})

   if figOutput:
      plt.figure()
      plt.semilogy(np.arange(1,len(errlist0)+1),errlist0,linewidth=3)
      plt.xlabel('n'); plt.ylabel('Iteration error')
      plt.legend(['Regular grid (damage)'])
      plt.gca().tick_params(labelsize=20) # set(gca,'FontSize',20,'FontName','Times')

      plt.figure()
      plt.plot(np.linspace(0,EpsM[0],ntimes+1),np.concatenate(([0],sigAvHist0[:,0])),linewidth=3)
      plt.xlabel(r'$\epsilon_{11}$'); plt.ylabel(r'$\sigma_{11}$')
      plt.legend(['Regular grid (mean strain-stress curve)'])
      plt.gca().tick_params(labelsize=20) # set(gca,'FontSize',20,'FontName','Times')

      plt.figure(); plt.gcf().add_subplot(projection='3d')
      plt.set_cmap(dmap)
      visu_3D_regular( grid0, bounds, dama0, slices, False )
      plt.gca().set_xlabel('X'); plt.gca().set_ylabel('Y'); plt.gca().set_zlabel('Z')
      colorbar3D(dama0,dmap)
      plt.title('Damage field on homogenous grid')
      plt.gca().set_aspect('equal')
      plt.gca().view_init(elev=viewangles[1],azim=viewangles[0])

if computeDamaM:

   # Compute the convolution kernel. Convolution on adaptive meshes appears to be non trivial (at least).
   # So a palliative workaround is simply to divide characteristic length by grid size in the frontier (because damage only appears in the frontier)
   # That is not satisfactory and a bit ugly but i didnt find better :(
   lenmor = lendam/(np.min(gridM.J))**(1/3)  # Equivalent length at Voronoi frontiers
   Xi2 = grid0.K1**2 + grid0.K2**2 + grid0.K3**2
   kernel = np.exp( -lenmor**2*Xi2/2 ) # Convolution kernel. TODO: maybe a factor (4?) to add in the exponential...
   dama_lawV.kernel = kernel

   epsiAdapt,sigiAdapt,damaAdapt,errlistAdapt,damaAvHistAdapt,sigAvHistAdapt,storedEnergyAdapt,lastresAdapt = \
      elastodamaFPM( gridM, EpsM, dama_lawV, lambda0v, mu0v, Tol, niter, ntimes, waitB, 1, [10] )

   # Save stuff
   epstAdapt = epsiAdapt+epsM
   scipy.io.savemat("elastodamaFPM.mat",{"epstAdapt":epstAdapt,"sigiAdapt":sigiAdapt,"sigAvHistAdapt":sigAvHistAdapt,"storedEnergyAdapt":storedEnergyAdapt,"gridM":vars(gridM),"EpsM":EpsM,"lastresAdapt":lastresAdapt,"errlistAdapt":errlistAdapt})

   if figOutput:
      plt.figure()
      plt.plot(np.linspace(0,EpsM[0],ntimes+1),np.concatenate(([0],sigAvHistAdapt[:,0])),linewidth=3)
      plt.xlabel(r'$\epsilon_{11}$'); plt.ylabel(r'$\sigma_{11}$')
      plt.legend(['Adapted grid (mean strain-stress curve)'])
      plt.gca().tick_params(labelsize=20) # set(gca,'FontSize',20,'FontName','Times')

      plt.figure()
      plt.semilogy(np.arange(1,len(errlistAdapt)+1),errlistAdapt,linewidth=3)
      plt.xlabel('n'); plt.ylabel('Iteration error')
      plt.legend(['Adapted grid (damage)'])
      plt.gca().tick_params(labelsize=20) # set(gca,'FontSize',20,'FontName','Times')

      # Display deformed grid
      plt.figure(); plt.gcf().add_subplot(projection='3d')
      plt.set_cmap(dmap)
      visu_3D_adaptive( grid0, phi, bounds, damaAdapt, slices, False, False )
      colorbar3D(damaAdapt,dmap)
      plt.gca().set_aspect('equal'); plt.gca().set_xlim(axislist[0:2]); plt.gca().set_ylim(axislist[2:4]); plt.gca().set_zlim(axislist[4:6])
      plt.gca().set_xlabel('X'); plt.gca().set_ylabel('Y'); plt.gca().set_zlabel('Z')
      plt.title('Damage field on adaptive grid')
      plt.gca().view_init(elev=viewangles[1],azim=viewangles[0])

plt.show()
