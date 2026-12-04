# ------------------------------------------------------------------------------
# SaltyFFTbox -- Python translation of the original Matlab/Octave code
# Python translation generated with Claude (Anthropic AI assistant)
# Original authors: Cédric Bellis  <bellis@lma.cnrs-mrs.fr>
#                   Renaud Ferrier <renaud.ferrier@emse.fr>
# Copyright (c) 2024 Cédric Bellis and Renaud Ferrier -- MIT License (see LICENSE)
# If you use SaltyFFTbox for your research, please cite:
#   C. Bellis and R. Ferrier, https://hal.science/hal-04211416v2/
# ------------------------------------------------------------------------------

# Mesh enrichment at the edges of a 2D Voronoi tesselation
# Run from the root folder of saltyfftbox_py (as for the Matlab version)

import os, sys, copy, warnings
from types import SimpleNamespace
import numpy as np
import scipy.io
import matplotlib.pyplot as plt
from matplotlib.colors import ListedColormap
plt.close('all')

for _root, _dirs, _files in os.walk('./Functions'): sys.path.insert(0,_root) # addpath(genpath('./Functions'))
sys.path.insert(0,'./physicalSolvers')                                         # addpath('./physicalSolvers')
from generateGrid import generateGrid
from Voronoi import Voronoi
from CPVoronoi import CPVoronoi
from blurNMove import blurNMove
from fourierBlur import fourierBlur
from pixelsInterpolation import pixelsInterpolation
from TF import TF
from ITF import ITF
from expand import expand
from average import average
from elasticity import elasticity
from dual_elasticity import dual_elasticity
from elastodamage_nonlocal import elastodamage_nonlocal
from elasticityFP import elasticityFP
from elasticityCG import elasticityCG
from elasticityFPM import elasticityFPM
from elasticityCGM import elasticityCGM
from elasticityDFP import elasticityDFP
from elasticityDCG import elasticityDCG
from elasticityDFPM import elasticityDFPM
from elasticityDCGM import elasticityDCGM
from elastoplasFP import elastoplasFP
from elastoplasFPM import elastoplasFPM
from elastodamaFP import elastodamaFP
from elastodamaFPM import elastodamaFPM
from contactRFP import contactRFP

## Parameters
n        = 2**8-1 # Grid width
m        = n   # Grid heigth
nseed    = 10  # Nb of Voronoi seed points
plotfreq = 3    # Plotting frequency for the grid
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
interpDist   = False   # If true, the distance on morphed mesh is computed by interpolating regular distance (disable for very thin w0)
compositePix = False    # If true, use composite pixels (only works for elasticity)
compoMethod  = 'Laminate' # Method for composite Pixel: 'Voigt', 'Reuss', 'HS' or 'Laminate'

computeMorph = True # If true, the movemesh is computed. If false, it is taken from a saved file
computeElas0 = True # Shall we do the elastic computation on the regular mesh?
computeElasM = True # Shall we do the elastic computation on the morphed mesh?
computePlas0 = False # Shall we do the elasto-plastic computation on the regular mesh?
computePlasM = False # Shall we do the elasto-plastic computation on the morphed mesh?
computeDama0 = False # Shall we do the elasto-damage computation on the regular mesh?
computeDamaM = False # Shall we do the elasto-damage computation on the morphed mesh?
computeCont0 = False # Shall we do the regularized contact computation on the regular mesh?
computeContM = False # Shall we do the regularized contact computation on the morphed mesh?. # TODO
waitB        = True # Shall we display wait bars? (cause at some point theyre annoying)
figOutput    = True # Shall we display figures?

computeDualElas0 = True # Solve elasticity with dual approach
computeDualElasM = True # Solve elasticity with dual approach on adaptive grid

# Constitutive model parameters
E0 = 400.; nu0 = 0.3  # Elastic Coefficients in the grains
yield0 = 1e10; Gc0 = 1e10 # Anelastic coefficients in the grains
#Em = 40.;   num = 0.2  # Elastic Coefficients at the interfaces
kn = 7e3; kt = 2.5e3  # Elastic Coefficients at the interfaces
yieldm = 1; Gcm = 3e-3 # Anelastic coefficients at the interfaces
lendam = w0/10 # Interphase characteristic length.
betm = 1e7# Contact regularization parameter. # TODO: tune
Tol = 1e-6 # Stopping criterion for mechanical computation
niter = 1000 # Nb iterations mechanical computation
linSolver = 'conjGrad' #'fixedPoint'; #'conjGrad'; # Linear solver.
NLprecond = 'Elastic' #'Elastic'; #'Secant'; # Preconditioner for nonlinear computations # TODO: 'Tangent'
ntimes = 10 # nb of (pseudo-)time increments (for elastoplastic and damage)

#timeStepSave = [1,3,4,5,6,7,8,9,10] # Time steps at which solution is saved
#timeStepSave = [10,30,35,40,45,50,60,70,80,90,100] # Time steps at which solution is saved (for damage computation)
timeStepSave = []

# Postprocess elasticity parameters
lam0 = nu0*E0/((1+nu0)*(1-2*nu0))
mu0  = E0/(2*(1+nu0))
#lamm = num*Em/((1+num)*(1-2*num))
#mum  = Em/(2*(1+num))
lamm = 2*lendam*(kn-2*kt) # Pass from interface to interphase model
mum  = 2*lendam*kt
#lamm = 100
#mum  = 70
#lamm = 12.6
#mum  = 15.8

if figOutput: # Stuff for figures
   from matplotlib_colormap import inferno_data
   dmap = ListedColormap(inferno_data)
   plt.rcParams.update({'font.size':16,'font.family':'serif','font.serif':['Times New Roman','Times','DejaVu Serif']}) # set(gca,'FontSize',16,'FontName','Times')

   # Compute display frequency
   l1 = np.arange(0,n,plotfreq); l2 = np.arange(0,m,plotfreq)
   ltot = l1[:,None] + l2[None,:]*n
   ltot = ltot.ravel(order='F')
   redshape = (len(l1),len(l2))

## Build the grid
grid0 = generateGrid( n, m, 1, 1, 1, 1, .5 )

####
## Just a small extra structure that describes the rectangular geometry
bounds = SimpleNamespace()
bounds.xmin = 0; bounds.xmax = 1 # Unit square
bounds.ymin = 0; bounds.ymax = 1 #

if computeMorph:
   ####
   ## Build periodic Voronoi tesselation and density map
   np.random.seed(0) # Fix random seed (Rem: numpy's random numbers differ from Matlab's rng(0))
   seeds = np.random.rand(nseed,2) # Randomly distribute the seeds

   first,distI = Voronoi( seeds, bounds, grid0, batch ) # Compute Voronoi tesselation
   densitable = amin + (amax-amin) * np.exp( -distI**2/(2*w0**2) )
   colortable = first

   # Plot target density map
   if figOutput:
      plt.figure()
      toplot = densitable
      plt.pcolormesh(grid0.X[:,:,0],grid0.Y[:,:,0],toplot[:,:,0],shading='auto',cmap=dmap); plt.title('Target density map'); plt.colorbar()
      plt.axis('equal')
      plt.axis([grid0.xmin, grid0.xmax, grid0.ymin, grid0.ymax])

   # Move the mesh
   gridM,bluri,_ = blurNMove(grid0,densitable,tolMA,deltaD,blurf,amax,amin,nitpr,bounds,waitB,hermite)

   # Save stuff
#   x = gridM.X; y = gridM.Y
#   F = gridM.F; J = gridM.J
   #scipy.io.savemat("PhysicalComputationsExamples/movedmeshes/voronoi1023x10s0.mat",{"x":x,"y":y,"bluri":bluri,"F":F,"J":J,"seeds":seeds,"distI":distI,"densitable":densitable,"colortable":colortable}) # This is for setting `computeMorph == false` at next computation

else: # if computeMorph == false: Just load the file (provided it has been created before)

   filename = 'PhysicalComputationsExamples/movedmeshes/voronoi'+str(n)+'x10s0.mat'
   if not os.path.isfile(filename):
      raise FileNotFoundError('Moved mesh file not found. You should probably put `computeMorph` to `true`.')

   data = scipy.io.loadmat(filename) # TODO: automatic stuff
   x = np.reshape(data['x'],(n,m,1)); y = np.reshape(data['y'],(n,m,1)); bluri = data['bluri'].item()
   F = np.reshape(data['F'],(n,m,1,-1)); J = np.reshape(data['J'],(n,m,1))
   seeds = data['seeds']; distI = np.reshape(data['distI'],(n,m,1)); densitable = np.reshape(data['densitable'],(n,m,1)); colortable = np.reshape(data['colortable'],(n,m,1))
   del data # Free some space

   # Generate gridM structure
   gridM = copy.copy(grid0)
   gridM.F = F; gridM.J = J
   gridM.X = x; gridM.Y = y

# Recompute reached density map
ControlFct0 = fourierBlur( densitable, bluri ) # Blur
reached = ControlFct0*(np.sum(1/ControlFct0)/(n*m)) # Normalize

# Get distribution of pixels surfaces
pixsurf0 = 1/grid0.nelems
pixsurfM = gridM.J.ravel(order='F')/gridM.nelems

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

   # A circle
   R = .1; Xc = .6; Yc = .5
   thl = np.arange(0,2*np.pi+0.1+1e-12,0.1)
   xli = R*np.cos(thl)+Xc+1/(2*n); yli = R*np.sin(thl)+Yc+1/(2*m)
   myMask = ((grid0.X-Xc)**2+(grid0.Y-Yc)**2>R**2)

   # Plot Voronoi boundaries
   plt.figure()
   plt.pcolormesh(grid0.X[:,:,0],grid0.Y[:,:,0],np.reshape(distI>=lendam,(n,m)).astype(float),shading='auto',cmap='gray'); plt.title('Microstructure (alt)')
   plt.axis('equal')
   plt.axis([grid0.xmin, grid0.xmax, grid0.ymin, grid0.ymax])
   plt.clim([0, 1.3]) # To prevent the background from being white
   plt.plot(xli,yli,color='red',linewidth=2)
   #s = plt.scatter(seeds[:,0],seeds[:,1],25,color=[1,0,0],marker='o')

   # Detail
   field = np.reshape(distI>=lendam,(n,m)).astype(float)
   field[myMask[:,:,0]] = 1.3
   plt.figure()
   plt.pcolormesh(grid0.X[:,:,0],grid0.Y[:,:,0],field,shading='auto',cmap='gray'); plt.title('Microstructure (detail)')
   plt.axis('equal')
   plt.axis([Xc-1.1*R, Xc+1.1*R, Yc-1.1*R, Yc+1.1*R])
   plt.clim([0, 1.3]) # To prevent the background from being white
   plt.plot(xli,yli,color='white',linewidth=30)

   # Plot distance map
   plt.figure()
   plt.pcolormesh(grid0.X[:,:,0],grid0.Y[:,:,0],np.reshape(distI,(n,m)),shading='auto',cmap=dmap); plt.title('Distance map'); plt.colorbar()
   plt.axis('equal')
   plt.axis([grid0.xmin, grid0.xmax, grid0.ymin, grid0.ymax])

   # Plot reached density map
   plt.figure()
   plt.pcolormesh(grid0.X[:,:,0],grid0.Y[:,:,0],reached[:,:,0],shading='auto',cmap=dmap); plt.title('Reached density map'); plt.colorbar()
   plt.axis('equal')
   plt.axis([grid0.xmin, grid0.xmax, grid0.ymin, grid0.ymax])

   # Display deformed grid
   plt.figure()
   #plt.pcolormesh(grid0.X[:,:,0],grid0.Y[:,:,0],colortable[:,:,0],shading='auto')
   plt.pcolormesh(grid0.X[:,:,0],grid0.Y[:,:,0],np.reshape(distI>=lendam,(n,m)).astype(float),shading='auto',cmap='gray')
   plt.clim([0, 1.3])
   plt.plot(xred,yred,color='#4DBEEE',linewidth=1.5)
   plt.plot(xred.T,yred.T,color='#D95319',linewidth=1.5)
   plt.axis('equal'); plt.axis([gridM.xmin, gridM.xmax, gridM.ymin, gridM.ymax])
   plt.title('Adapted grid using Monge-Ampere equation')

   # Display pixel surface distribution
   plt.figure()
   plt.hist(pixsurfM,50)
   plt.ylabel('nb. pixels'); plt.xlabel('surface')
   plt.title('Pix. surface distribution')

#   # Store counts and centers for csv output
#   hcounts,hedges = np.histogram(pixsurfM,50); hcenters = .5*(hedges[:-1]+hedges[1:])
#   np.savetxt('histogram.csv',np.column_stack((hcounts,hcenters)),delimiter=',')

####
## Prepare mechanical computation

distImat = np.reshape(distI,(n,m,1),order='F')

# Material parameters for morphed mesh
lambdav = lam0*np.ones(n*m); muv = mu0*np.ones(n*m); yieldis = yield0*np.ones(n*m); Gcdis = Gc0*np.ones(n*m) # Default material properties
betv = np.zeros(n*m)

if interpDist:
   distancexy = pixelsInterpolation( grid0, gridM, distImat, bounds, True )
else: # Recompute distance (it adds some computational cost)
   _,distancexy = Voronoi( seeds, bounds, gridM, batch )

   # Get the derivative of distance function (to know interface normal)
   Distance = TF(distancexy)
   GX = 1j * Distance*gridM.K1; GY = 1j * Distance*gridM.K2
   gdx = ITF(GX); gdy = ITF(GX)  # Gradient on computation space
   gx = (gridM.F[:,:,:,1]*gdx  - gridM.F[:,:,:,2]*gdy) / gridM.J # Gradient in physical space
   gy = (-gridM.F[:,:,:,2]*gdx + gridM.F[:,:,:,0]*gdy) / gridM.J
   no = np.sqrt(gx**2+gy**2); nx = gx/no; ny = gy/no # Interface normal

   # Project F onto the interface normal. n'*F*n
   dl = nx * (gridM.F[:,:,:,0]*nx + gridM.F[:,:,:,2]*ny) + ny * (gridM.F[:,:,:,2]*nx + gridM.F[:,:,:,1]*ny)
   lmin = np.min(dl)/n # Minimal length of a pixel in the normal direction (we assume the grid has nxn pixels, and a size 1)
   lmax = np.max(dl)/n

interfaces = np.flatnonzero(distancexy.ravel(order='F')<lendam) # Points that are inside the interface. /!\ in elasticity, interface width has potentially a high impact /!\.
lambdav[interfaces] = lamm; muv[interfaces] = mum; yieldis[interfaces] = yieldm; Gcdis[interfaces] = Gcm # Interface properties
betv[interfaces] = betm
lambdav = np.reshape(lambdav,(n,m,1),order='F') # Put stuff back to matrix format
muv     = np.reshape(muv,(n,m,1),order='F')
yieldv  = np.reshape(yieldis,(n,m,1),order='F')
Gcv     = np.reshape(Gcdis,(n,m,1),order='F')
betv    = np.reshape(betv,(n,m,1),order='F')

cmaskM = np.zeros(n*m); cmaskM[interfaces] = 1; cmaskM = np.reshape(cmaskM,(n,m,1),order='F') # This is the indicative function of the interfaces

# Determine background material (ie. preconditioner). This is empirical and apparenly seems to potentially work.
lambda0v = 0. # Apparently it works...

eigmin=np.inf*np.ones((n,m,1)); eigmax=np.zeros((n,m,1))
for i1 in range(n):
    for i2 in range(m):
        for i3 in range(1):
           Finvlocal=np.array([[gridM.F[i1,i2,i3,1], -gridM.F[i1,i2,i3,2]], [-gridM.F[i1,i2,i3,2], gridM.F[i1,i2,i3,0]]])/gridM.J[i1,i2,i3]
           eiglocal=np.linalg.eigvalsh(2*muv[i1,i2,0]*gridM.J[i1,i2,i3]*Finvlocal@Finvlocal)
           eigmin[i1,i2,i3]=min(eigmin[i1,i2,i3],np.min(eiglocal)); eigmax[i1,i2,i3]=max(eigmax[i1,i2,i3],np.max(eiglocal))
eigmaxmax = np.max(eigmax); eigminmin = np.min(eigmin)
StiffRatioM = eigmaxmax/eigminmin
mu0v = (eigminmin+eigmaxmax)/2

# Constitutive law structures for morphed mesh
if compositePix:
   elas_lawV = CPVoronoi( seeds, bounds, gridM, batch, lam0, mu0, lamm, mum, lendam, compoMethod, lambda0v, mu0v )
else:
   elas_lawV = SimpleNamespace() # Elasticity
   elas_lawV.lambda_ = lambdav; elas_lawV.mu = muv
   elas_lawV.funct = elasticity # The function that evaluates the elasticity law

dama_lawV = SimpleNamespace() # Damage
dama_lawV.elas = elas_lawV # Describes the elasticity part
dama_lawV.Gc = Gcv; dama_lawV.lendam = lendam
dama_lawV.cmask = cmaskM
dama_lawV.restif = 1e-2 # Residual stiffness.
# FIXME: i'm pretty sure restif can be set to 0 without significant impact on convergence.
# But convergence is such a nightmare right now that I leave it as is for now.
dama_lawV.funct = elastodamage_nonlocal

# Material parameters for regular grid
lambdan = lam0*np.ones(n*m); mun = mu0*np.ones(n*m); yieldisn = yield0*np.ones(n*m); Gcdisn = Gc0*np.ones(n*m) # Default material properties
betn = np.zeros(n*m)
interfaces = np.flatnonzero(distImat.ravel(order='F')<lendam)
lambdan[interfaces] = lamm; mun[interfaces] = mum; yieldisn[interfaces] = yieldm; Gcdisn[interfaces] = Gcm # Interface properties
betn[interfaces] = betm
lambdan = np.reshape(lambdan,(n,m,1),order='F') # Put stuff back to matrix format
mun     = np.reshape(mun,(n,m,1),order='F')
yieldn  = np.reshape(yieldisn,(n,m,1),order='F')
Gcn     = np.reshape(Gcdisn,(n,m,1),order='F')
betn    = np.reshape(betn,(n,m,1),order='F')

cmask0 = np.zeros(n*m); cmask0[interfaces] = 1; cmask0 = np.reshape(cmask0,(n,m,1),order='F') # This is the indicative function of the interfaces

lambda0n = 0.; mu0n = .5*(mu0+mum) # Background material (simply via average)
StiffRatio0 = mu0/mum

# Constitutive law structures for regular grid
if compositePix:
   elas_lawN = CPVoronoi( seeds, bounds, grid0, batch, lam0, mu0, lamm, mum, lendam, compoMethod, lambda0n, mu0n )
else:
   elas_lawN = SimpleNamespace() # Elasticity
   elas_lawN.lambda_ = lambdan; elas_lawN.mu = mun
   elas_lawN.funct = elasticity # The function that evaluates the elasticity law

dama_lawN = SimpleNamespace() # Damage
dama_lawN.elas = elas_lawN # Describes the elasticity part
dama_lawN.Gc = Gcn; dama_lawN.lendam = lendam
dama_lawN.cmask = cmask0
dama_lawN.restif = 1e-2 # Residual stiffness.
dama_lawN.funct = elastodamage_nonlocal

# Tensor component notation : 11 22 33 12 13 23
# Loading
EpsM = 0.015*np.array([1., -1., 0., 0., 0., 0.])

epsM = expand(EpsM,grid0) # Homogeneous field on the grid

if figOutput:
   Edis  = muv*(3*lambdav+2*muv)/(lambdav+muv) # Young modulus on adaptive mesh (just for displaying)
   Edisn = mun*(3*lambdan+2*mun)/(lambdan+mun) # Young modulus on regular mesh (just for displaying)

#   plt.figure()
#   plt.pcolormesh(grid0.X[:,:,0],grid0.Y[:,:,0],Edisn[:,:,0],shading='auto',cmap=dmap); plt.title('E on homogeneous grid'); plt.colorbar()
#   plt.axis('equal')
#   plt.axis([gridM.xmin, gridM.xmax, gridM.ymin, gridM.ymax])

#   plt.figure()
#   plt.pcolormesh(gridM.X[:,:,0],gridM.Y[:,:,0],Edis[:,:,0],shading='auto',cmap=dmap); plt.title('E with mapping'); plt.colorbar()
#   plt.axis('equal')
#   plt.axis([gridM.xmin, gridM.xmax, gridM.ymin, gridM.ymax])

   # Plot Voronoi boundaries
   plt.figure()
   plt.pcolormesh(gridM.X[:,:,0],gridM.Y[:,:,0],np.reshape(distancexy>=lendam,(n,m)).astype(float),shading='auto',cmap='gray'); plt.title('Microstructure on adaptive grid')
   plt.axis('equal')
   plt.axis([gridM.xmin, gridM.xmax, gridM.ymin, gridM.ymax])
   plt.plot(xli,yli,color='red',linewidth=2)
   plt.clim([0, 1.3]) # To prevent the background from being white

   # Detail
   myMask = ((gridM.X-Xc)**2+(gridM.Y-Yc)**2>R**2)
   field = np.reshape(distancexy>=lendam,(n,m)).astype(float)
   field[myMask[:,:,0]] = 1.3
   plt.figure()
   plt.pcolormesh(gridM.X[:,:,0],gridM.Y[:,:,0],field,shading='auto',cmap='gray'); plt.title('Microstructure (detail)')
   plt.axis('equal')
   plt.axis([Xc-1.1*R, Xc+1.1*R, Yc-1.1*R, Yc+1.1*R])
   plt.clim([0, 1.3]) # To prevent the background from being white
   plt.plot(xli,yli,color='white',linewidth=30)

####
## Mechanical computations.
if computeElas0:

   if linSolver=='fixedPoint':
      epsi,errlist0 = elasticityFP( grid0, EpsM, elas_lawN, lambda0n, mu0n, Tol, niter, waitB )
   elif linSolver=='conjGrad':
      epsi,errlist0 = elasticityCG( grid0, EpsM, elas_lawN, lambda0n, mu0n, Tol, niter, waitB )
   else:
      warnings.warn('linear solver is unknown')

   # Compute elastic energy
   sigi      = elas_lawN.funct(elas_lawN,epsi+epsM)
   locProd   = .5*(epsi+epsM)*sigi
   locEnergy = (locProd[:,:,:,0] + locProd[:,:,:,1] + locProd[:,:,:,2]
               + 2*locProd[:,:,:,3] + 2*locProd[:,:,:,4] + 2*locProd[:,:,:,5])
   energy0   = np.sum(locEnergy)/grid0.nelems

   print('energy0 = %.15f' % energy0)

   # Compute displacement. TODO: compute compatibility with eps12
   Fepsi11 = TF(epsi[:,:,:,0]); Fepsi22 = TF(epsi[:,:,:,1])
   Fux = -1j*Fepsi11/grid0.K1; Fux[grid0.Ind1_0,:,:] = 0
   Fuy = -1j*Fepsi22/grid0.K2; Fuy[:,grid0.Ind2_0,:] = 0
   ux = ITF(Fux); uy = ITF(Fuy)
   #u = uFromEpsilon(epsi,grid0) # TODO: use this

   # Add mean strain
   ux = ux + EpsM[0]*(grid0.X-.5*(grid0.xmin+grid0.xmax))
   uy = uy + EpsM[1]*(grid0.Y-.5*(grid0.ymin+grid0.ymax))

   epsiU = epsi # Just an alias to get access to it once it has been erased by adaptive computation

   if figOutput:
      plt.figure()
      plt.semilogy(np.arange(1,len(errlist0)+1),errlist0,linewidth=3)
      plt.xlabel('n'); plt.ylabel('Iteration error')
      plt.legend(['Regular grid'])
      plt.gca().tick_params(labelsize=20) # set(gca,'FontSize',20,'FontName','Times')

      plt.figure()
      plt.pcolormesh(grid0.X[:,:,0],grid0.Y[:,:,0],epsi[:,:,0,0],shading='auto',cmap=dmap); plt.colorbar()
      plt.title(r'$\varepsilon_{11}$ on homogenous grid')
      plt.axis('equal')

      plt.figure()
      plt.pcolormesh(grid0.X[:,:,0],grid0.Y[:,:,0],epsi[:,:,0,1],shading='auto',cmap=dmap); plt.colorbar()
      plt.title(r'$\varepsilon_{22}$ on homogenous grid')
      plt.axis('equal')

      plt.figure()
      plt.pcolormesh(grid0.X[:,:,0],grid0.Y[:,:,0],epsi[:,:,0,3],shading='auto',cmap=dmap); plt.colorbar()
      plt.title(r'$\varepsilon_{12}$ on homogenous grid')
      plt.axis('equal')

      plt.figure()
      plt.pcolormesh(grid0.X[:,:,0],grid0.Y[:,:,0],ux[:,:,0],shading='auto',cmap=dmap); plt.colorbar()
      plt.title('$u_x$ on homogenous grid')
      plt.axis('equal')

      plt.figure()
      plt.pcolormesh(grid0.X[:,:,0],grid0.Y[:,:,0],uy[:,:,0],shading='auto',cmap=dmap); plt.colorbar()
      plt.title('$u_y$ on homogenous grid')
      plt.axis('equal')

if computeDualElas0:

   elas_lawD = copy.copy(elas_lawN)
   elas_lawD.funct = dual_elasticity

   if computeElas0: # Use previously-determined average stress as required stress
      SigM = average(sigi)
   else:
      SigM = EpsM # An average stress
   sigM = expand(SigM,grid0)

   # Dual reference medium (with basic mu0n the fixed point does not converge)
   mu0nD = 2/(1/mu0+1/mum)

   if linSolver=='fixedPoint':
      sigi,errlistD0 = elasticityDFP( grid0, SigM, elas_lawD, lambda0n, mu0nD, Tol, niter, waitB )
   elif linSolver=='conjGrad':
      sigi,errlistD0 = elasticityDCG( grid0, SigM, elas_lawD, lambda0n, mu0nD, Tol, niter, waitB )
   else:
      warnings.warn('linear solver is unknown')

   epsi      = elas_lawD.funct(elas_lawD,sigi+sigM)
   locProd   = .5*(sigi+sigM)*epsi
   locEnergy = (locProd[:,:,:,0] + locProd[:,:,:,1] + locProd[:,:,:,2]
               + 2*locProd[:,:,:,3] + 2*locProd[:,:,:,4] + 2*locProd[:,:,:,5])
   energy0D  = np.sum(locEnergy)/grid0.nelems

   print('energy0D = %.15f' % energy0D) # Normally, it should converge towards same result as energy0.

if computePlas0:
   # For now here we ignore Fixed Point VS Conjugate Gradient stuff.
   epsi,cupl,errlist0 = elastoplasFP( grid0, EpsM, lambdan, mun, yieldn, lambda0n, mu0n, Tol, niter, ntimes, waitB )

   if figOutput:
      plt.figure()
      plt.semilogy(np.arange(1,len(errlist0)+1),errlist0,linewidth=3)
      plt.xlabel('n'); plt.ylabel('Iteration error')
      plt.legend(['Regular grid (plasticity)'])
      plt.gca().tick_params(labelsize=20) # set(gca,'FontSize',20,'FontName','Times')

      plt.figure()
      plt.pcolormesh(grid0.X[:,:,0],grid0.Y[:,:,0],cupl[:,:,0],shading='auto',cmap=dmap); plt.title('cumulated plasticity on homogenous grid'); plt.colorbar()
      plt.axis('equal')

if computeDama0:

   # Compute the convolution kernel
   Xi2 = grid0.K1**2 + grid0.K2**2 + grid0.K3**2
   kernel = np.exp( -lendam**2*Xi2/2 ) # Convolution kernel. TODO: maybe a factor to add in the exponential...
   dama_lawN.kernel = kernel

   # Decide if the elastic preconditionner is activated.
   if linSolver=='fixedPoint':
      CGPrecond = 0
   elif linSolver=='conjGrad' and NLprecond=='Elastic':
      CGPrecond = 1 # Preconditionned fixed point, equivalent to Newton-Krylov with constant operator
   elif linSolver=='conjGrad' and NLprecond=='Secant':
      CGPrecond = 2  # equivalent to Newton-Krylov with secant operator
   else:
      warnings.warn('linear solver is unknown')

   epsi0,sigi0,dama0,errlist0,damaAvHist0,sigAvHist0,storedEnergy0,lastres0 = \
       elastodamaFP( grid0, EpsM, dama_lawN, lambda0n, mu0n, Tol, niter, ntimes, waitB, CGPrecond, timeStepSave )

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

      plt.figure()
      plt.pcolormesh(grid0.X[:,:,0],grid0.Y[:,:,0],dama0[:,:,0],shading='auto',cmap=dmap); plt.title('damage on homogenous grid'); plt.colorbar()
      plt.axis('equal')

if computeCont0: # Regularized contact

   # Decide if the elastic preconditionner is activated
   if linSolver=='fixedPoint':
      CGPrecond = False
   elif linSolver=='conjGrad':
      CGPrecond = True # We do a preconditionned fixed point, which is equivalent to Newton-Krylov with constant operator
   else:
      warnings.warn('linear solver is unknown')

   epsi0,errlist0,sigAvHist0,storedEnergy0 = contactRFP( grid0, EpsM, lambdan, mun, betn, lambda0n, mu0n, Tol, niter, ntimes, waitB, CGPrecond, timeStepSave )

   epst0 = epsi0+epsM # Total strain

   # Compute displacement. TODO: compute compatibility with eps12
   Fepsi11 = TF(epsi0[:,:,:,0]); Fepsi22 = TF(epsi0[:,:,:,1])
   Fux = -1j*Fepsi11/grid0.K1; Fux[grid0.Ind1_0,:,:] = 0
   Fuy = -1j*Fepsi22/grid0.K2; Fuy[:,grid0.Ind2_0,:] = 0
   ux = ITF(Fux); uy = ITF(Fuy)

   # Add mean strain
   ux = ux + EpsM[0]*(grid0.X-.5*(grid0.xmin+grid0.xmax))
   uy = uy + EpsM[1]*(grid0.Y-.5*(grid0.ymin+grid0.ymax))

   if figOutput:
      plt.figure()
      plt.semilogy(np.arange(1,len(errlist0)+1),errlist0,linewidth=3)
      plt.xlabel('n'); plt.ylabel('Iteration error')
      plt.legend(['Regular grid (contact)'])
      plt.gca().tick_params(labelsize=20) # set(gca,'FontSize',20,'FontName','Times')

      plt.figure()
      plt.plot(np.linspace(0,EpsM[0],ntimes+1),np.concatenate(([0],sigAvHist0[:,0])),linewidth=3)
      plt.xlabel(r'$\epsilon_{11}$'); plt.ylabel(r'$\sigma_{11}$')
      plt.legend(['Regular grid (mean strain-stress curve)'])
      plt.gca().tick_params(labelsize=20) # set(gca,'FontSize',20,'FontName','Times')

      plt.figure()
      plt.pcolormesh(grid0.X[:,:,0],grid0.Y[:,:,0],epsi0[:,:,0,0],shading='auto',cmap=dmap); plt.colorbar()
      plt.title(r'$\varepsilon_{11}$ on homogenous grid')
      plt.axis('equal')

      plt.figure()
      plt.pcolormesh(grid0.X[:,:,0],grid0.Y[:,:,0],epsi0[:,:,0,1],shading='auto',cmap=dmap); plt.colorbar()
      plt.title(r'$\varepsilon_{22}$ on homogenous grid')
      plt.axis('equal')

      plt.figure()
      plt.pcolormesh(grid0.X[:,:,0],grid0.Y[:,:,0],epsi0[:,:,0,3],shading='auto',cmap=dmap); plt.colorbar()
      plt.title(r'$\varepsilon_{12}$ on homogenous grid')
      plt.axis('equal')

      plt.figure()
      plt.pcolormesh(grid0.X[:,:,0],grid0.Y[:,:,0],ux[:,:,0],shading='auto',cmap=dmap); plt.colorbar()
      plt.title('$u_x$ on homogenous grid')
      plt.axis('equal')

      plt.figure()
      plt.pcolormesh(grid0.X[:,:,0],grid0.Y[:,:,0],uy[:,:,0],shading='auto',cmap=dmap); plt.colorbar()
      plt.title('$u_y$ on homogenous grid')
      plt.axis('equal')

if computeElasM:

   if linSolver=='fixedPoint':
      epsi,errlistAdapt = elasticityFPM( gridM, EpsM, elas_lawV, lambda0v, mu0v, Tol, niter, waitB ) # The computation by itself
   elif linSolver=='conjGrad':
      epsi,errlistAdapt = elasticityCGM( gridM, EpsM, elas_lawV, lambda0v, mu0v, Tol, niter, waitB )
   else:
      warnings.warn('linear solver is unknown')

   # Compute elastic energy
   sigi        = elas_lawV.funct(elas_lawV,epsi+epsM)
   locProd     = .5*(epsi+epsM)*sigi
   locEnergy   = (locProd[:,:,:,0] + locProd[:,:,:,1] + locProd[:,:,:,2]
                 + 2*locProd[:,:,:,3] + 2*locProd[:,:,:,4] + 2*locProd[:,:,:,5])
   energyAdapt = np.sum(locEnergy.ravel(order='F')*gridM.J.ravel(order='F'))/grid0.nelems

   print('energyAdapt = %.15f' % energyAdapt)

   if figOutput:
      plt.figure()
      plt.semilogy(np.arange(1,len(errlistAdapt)+1),errlistAdapt,linewidth=3)
      plt.xlabel('n'); plt.ylabel('Iteration error')
      plt.legend(['Adapted grid'])
      plt.gca().tick_params(labelsize=20) # set(gca,'FontSize',20,'FontName','Times')

      # Colorbar bounds
      emin = min( np.min(epsiU[:,:,0,0]), np.min(epsi[:,:,0,0]))
      emax = max( np.max(epsiU[:,:,0,0]), np.max(epsi[:,:,0,0]))

      plt.figure()
      plt.pcolormesh(grid0.X[:,:,0],grid0.Y[:,:,0],epsiU[:,:,0,0],shading='auto',cmap=dmap); plt.colorbar()
      plt.title(r'$\varepsilon_{11}$ on homogenous grid')
      plt.axis('equal'); plt.clim([emin, emax])
      plt.plot(xli,yli,color='white',linewidth=2)

      plt.figure()
      plt.pcolormesh(gridM.X[:,:,0],gridM.Y[:,:,0],epsi[:,:,0,0],shading='auto',cmap=dmap); plt.colorbar()
      plt.title(r'$\varepsilon_{11}$ with mapping')
      plt.axis('equal'); plt.clim([emin, emax])
      plt.plot(xli,yli,color='white',linewidth=2)

      # Detail
      plt.figure()
      plt.pcolormesh(grid0.X[:,:,0],grid0.Y[:,:,0],epsiU[:,:,0,0],shading='auto',cmap=dmap); plt.colorbar()
      plt.title(r'$\varepsilon_{11}$ on homogenous grid (detail)')
      plt.axis('equal'); plt.clim([emin, emax])
      plt.axis([Xc-1.1*R, Xc+1.1*R, Yc-1.1*R, Yc+1.1*R])
      plt.plot(xli,yli,color='white',linewidth=30)

      # Detail
      plt.figure()
      plt.pcolormesh(gridM.X[:,:,0],gridM.Y[:,:,0],epsi[:,:,0,0],shading='auto',cmap=dmap); plt.colorbar()
      plt.title(r'$\varepsilon_{11}$ with mapping (detail)')
      plt.axis('equal'); plt.clim([emin, emax])
      plt.axis([Xc-1.1*R, Xc+1.1*R, Yc-1.1*R, Yc+1.1*R])
      plt.plot(xli,yli,color='white',linewidth=30)

      plt.figure()
      plt.pcolormesh(gridM.X[:,:,0],gridM.Y[:,:,0],epsi[:,:,0,1],shading='auto',cmap=dmap); plt.colorbar()
      plt.title(r'$\varepsilon_{22}$ with mapping')
      plt.axis('equal')

      plt.figure()
      plt.pcolormesh(gridM.X[:,:,0],gridM.Y[:,:,0],epsi[:,:,0,3],shading='auto',cmap=dmap); plt.colorbar()
      plt.title(r'$\varepsilon_{12}$ with mapping')
      plt.axis('equal')

if computeDualElasM:

   elas_lawW = copy.copy(elas_lawV)
   elas_lawW.funct = dual_elasticity

   if computeElasM: # Use previously-determined average stress as required stress
      SigM = np.zeros((1,6))
      for i in range(6):
         sigij = sigi[:,:,:,i]
         SigM[0,i] = np.sum(sigij.ravel(order='F')*gridM.J.ravel(order='F'))/gridM.nelems
   else:
      SigM = EpsM # An average stress
   sigM = expand(SigM,grid0)

   # Dual reference medium
   mu0vD = 2/(1/eigmaxmax+1/eigminmin)

   if linSolver=='fixedPoint': # Rem: this does not always converge. If so, decrease mu0vD
      sigi,errlistD0 = elasticityDFPM( gridM, SigM, elas_lawW, lambda0v, .5*mu0vD, Tol, niter, waitB )
   elif linSolver=='conjGrad':
      sigi,errlistD0 = elasticityDCGM( gridM, SigM, elas_lawW, lambda0v, mu0vD, Tol, niter, waitB )
   else:
      warnings.warn('linear solver is unknown')

   epsi          = elas_lawW.funct(elas_lawW,sigi+sigM)
   locProd       = .5*(sigi+sigM)*epsi
   locEnergy     = (locProd[:,:,:,0] + locProd[:,:,:,1] + locProd[:,:,:,2]
                   + 2*locProd[:,:,:,3] + 2*locProd[:,:,:,4] + 2*locProd[:,:,:,5])
   energyAdaptD  = np.sum(locEnergy.ravel(order='F')*gridM.J.ravel(order='F'))/grid0.nelems

   print('energyAdaptD = %.15f' % energyAdaptD)
   # Here i'm pretty sure its not supposed to be the same result as energyAdapt.
   # Because the symmetry of the problem has been lost.
   # TODO: extensive tests should determine the full homogeneous Hooke tensor,
   # and see if both converge towards the same thing.

if computePlasM:

   # For now here we ignore Fixed Point VS Conjugate Gradient stuff.
   epsi,cupl,errlistAdapt = elastoplasFPM( gridM, EpsM, lambdav, muv, yieldv, lambda0v, mu0v, Tol, niter, ntimes, waitB )

   if figOutput:
      plt.figure()
      plt.semilogy(np.arange(1,len(errlistAdapt)+1),errlistAdapt,linewidth=3)
      plt.xlabel('n'); plt.ylabel('Iteration error')
      plt.legend(['Adapted grid (plasticity)'])
      plt.gca().tick_params(labelsize=20) # set(gca,'FontSize',20,'FontName','Times')

      plt.figure()
      plt.pcolormesh(gridM.X[:,:,0],gridM.Y[:,:,0],cupl[:,:,0],shading='auto',cmap=dmap); plt.title('cumulated plasticity with mapping'); plt.colorbar()
      plt.axis('equal')

if computeDamaM:

   # Compute the convolution kernel. Convolution on adaptive meshes appears to be non trivial (at least).
   # So a palliative workaround is simply to divide characteristic length by grid size in the frontier (because damage only appears in the frontier)
   # That is not satisfactory and a bit ugly but i didnt find better :(
   lenmor = lendam/np.sqrt(np.min(gridM.J))  # Equivalent length at Voronoi frontiers
   Xi2 = grid0.K1**2 + grid0.K2**2 + grid0.K3**2
   kernel = np.exp( -lenmor**2*Xi2/2 ) # Convolution kernel. TODO: maybe a factor (4?) to add in the exponential...
   dama_lawV.kernel = kernel

   # Decide if the elastic preconditionner is activated.
   if linSolver=='fixedPoint':
      CGPrecond = 0
   elif linSolver=='conjGrad' and NLprecond=='Elastic':
      CGPrecond = 1 # Preconditionned fixed point, equivalent to Newton-Krylov with constant operator
   elif linSolver=='conjGrad' and NLprecond=='Secant':
      CGPrecond = 2  # equivalent to Newton-Krylov with secant operator
   else:
      warnings.warn('linear solver is unknown')

   epsiAdapt,sigiAdapt,damaAdapt,errlistAdapt,damaAvHistAdapt,sigAvHistAdapt,storedEnergyAdapt,lastresAdapt = \
      elastodamaFPM( gridM, EpsM, dama_lawV, lambda0v, mu0v, Tol, niter, ntimes, waitB, CGPrecond, timeStepSave )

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

      plt.figure()
      plt.pcolormesh(gridM.X[:,:,0],gridM.Y[:,:,0],damaAdapt[:,:,0],shading='auto',cmap=dmap); plt.title('damage with mapping'); plt.colorbar()
      plt.axis('equal')

plt.show()
