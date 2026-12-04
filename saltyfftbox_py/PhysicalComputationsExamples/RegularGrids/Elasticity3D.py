# ------------------------------------------------------------------------------
# SaltyFFTbox -- Python translation of the original Matlab/Octave code
# Python translation generated with Claude (Anthropic AI assistant)
# Original authors: Cédric Bellis  <bellis@lma.cnrs-mrs.fr>
#                   Renaud Ferrier <renaud.ferrier@emse.fr>
# Copyright (c) 2024 Cédric Bellis and Renaud Ferrier -- MIT License (see LICENSE)
# If you use SaltyFFTbox for your research, please cite:
#   C. Bellis and R. Ferrier, https://hal.science/hal-04211416v2/
# ------------------------------------------------------------------------------

###############################################
###############################################
#             3D Elastic problem              #
#     from Moulinec, Suquet, CMAME 1998       #
###############################################
###############################################
# Run from the root folder of saltyfftbox_py (as for the Matlab version)

import os, sys
from types import SimpleNamespace
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.colors import ListedColormap
plt.close('all')

for _root, _dirs, _files in os.walk('./Functions/'): sys.path.insert(0,_root) # addpath(genpath('./Functions/'))
from generateGrid import generateGrid
from Spheres import Spheres
from expand import expand
from elasticity import elasticity
from normC0 import normC0
from fixedpoint import fixedpoint

##
######################## Problem data #########################

# Materials
Eincl=400.; nuincl=0.3
Emat=60.;  numat=0.2

# Tensor component notation : 11 22 33 12 13 23
# Loading
EpsVal=(1.e-3)*np.array([1., 0., 0., 0., 0., 0.])

# Cell size
H1=1; H2=1; H3=1

# Odd number of pixels along direction 1
N1=2**(7)+1 #(N2=N1)
# Third direction
N3=1

# Stopping criterion (to be normalized by loading norm) : fixed point
Tol=1.e-6

##
######################## Mesh ########################

N2=N1*int(np.floor(H2/H1)); N2=2*int(np.floor(N2/2))+1 # to get an odd number
grid0 = generateGrid( N1, N2, N3, H1, H2, H3, 0 )

##
########################  Material ########################

# Circular inclusions
R=[0.125, 0.125, 0.125, 0.125, 0.125, 0.125, 0.125]
C1=[0.8*H1/10, 2.9*H1/10, 2.8*H1/10, 5.5*H1/10, 6.*H1/10, 8.2*H1/10, 9.5*H1/10]
C2=[0.65*H2/10, 3.5*H2/10, 7.5*H2/10, 0.25*H2/10, 5.*H2/10, 7.5*H2/10, 4*H2/10]
Incl,_=Spheres(R,C1,C2,grid0.X,grid0.Y)

E=Eincl*Incl+Emat*(1-Incl)
nu=nuincl*Incl+numat*(1-Incl)

# Elasticity parameters
lambda_=E*nu/((1+nu)*(1-2*nu))
mu = E/(2*(1+nu))

##
######################## Cell problems solution computation ########################

Eps = expand(EpsVal,grid0)

# Reference elasticity
lambda0=(np.max(lambda_)+np.min(lambda_))/2
mu0=(np.max(mu)+np.min(mu))/2


##
######################## Compute problem solution ########################

elas_law = SimpleNamespace() # Elasticity
elas_law.lambda_ = lambda_; elas_law.mu = mu
elas_law.funct = elasticity # The function that evaluates the elasticity law

# The error is here normalized relatively to the loading
NC0Eps=normC0(lambda0,mu0,Eps)

epsf,sig,errlist = fixedpoint(elas_law,lambda0,mu0,Eps,Tol*NC0Eps,grid0)
errlist=errlist/NC0Eps
eps=Eps+epsf

##
######################## Figures ########################

from matplotlib_colormap import *
dmap=ListedColormap(inferno_data)
PlotPlane=0
plt.rcParams.update({'font.size':16,'font.family':'serif','font.serif':['Times New Roman','Times','DejaVu Serif']}) # set(gca,'FontSize',16,'FontName','Times')

plt.figure(1); plt.clf()
plt.pcolormesh(grid0.X[:,:,PlotPlane],grid0.Y[:,:,PlotPlane],E[:,:,PlotPlane],shading='auto',cmap=dmap); plt.title('Microstructure'); plt.colorbar()
plt.axis('equal')
plt.axis([grid0.xmin, grid0.xmax, grid0.ymin, grid0.ymax])

plt.figure(2); plt.clf()
plt.semilogy(np.arange(1,len(errlist)+1),errlist,linewidth=1.5); plt.xlim([1, len(errlist)]); plt.title('Error: residual')

plt.figure(11); plt.clf()
plt.pcolormesh(grid0.X[:,:,PlotPlane],grid0.Y[:,:,PlotPlane],eps[:,:,PlotPlane,0],shading='auto',cmap=dmap); plt.title(r'$\varepsilon_{11}$'); plt.colorbar()
plt.axis('equal')
plt.axis([grid0.xmin, grid0.xmax, grid0.ymin, grid0.ymax])

plt.figure(12); plt.clf()
plt.pcolormesh(grid0.X[:,:,PlotPlane],grid0.Y[:,:,PlotPlane],eps[:,:,PlotPlane,1],shading='auto',cmap=dmap); plt.title(r'$\varepsilon_{22}$'); plt.colorbar()
plt.axis('equal')
plt.axis([grid0.xmin, grid0.xmax, grid0.ymin, grid0.ymax])

plt.figure(13); plt.clf()
plt.pcolormesh(grid0.X[:,:,PlotPlane],grid0.Y[:,:,PlotPlane],eps[:,:,PlotPlane,3],shading='auto',cmap=dmap); plt.title(r'$\varepsilon_{12}$'); plt.colorbar()
plt.axis('equal')
plt.axis([grid0.xmin, grid0.xmax, grid0.ymin, grid0.ymax])

plt.show()
