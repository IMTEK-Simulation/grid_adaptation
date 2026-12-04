# ------------------------------------------------------------------------------
# SaltyFFTbox -- Python translation of the original Matlab/Octave code
# Python translation generated with Claude (Anthropic AI assistant)
# Original authors: Cédric Bellis  <bellis@lma.cnrs-mrs.fr>
#                   Renaud Ferrier <renaud.ferrier@emse.fr>
# Copyright (c) 2024 Cédric Bellis and Renaud Ferrier -- MIT License (see LICENSE)
# If you use SaltyFFTbox for your research, please cite:
#   C. Bellis and R. Ferrier, https://hal.science/hal-04211416v2/
# ------------------------------------------------------------------------------

# Optimal control is fun cause u can draw funny thigs with it lol
# Run from the root folder of saltyfftbox_py (as for the Matlab version)

import os, sys, warnings
from types import SimpleNamespace
import numpy as np
import matplotlib.pyplot as plt
from PIL import Image
plt.close('all')

for _root, _dirs, _files in os.walk('./Functions'): sys.path.insert(0,_root) # addpath(genpath('./Functions'))
from generateGrid import generateGrid
from blurNMove import blurNMove

amax = 5; amin = 1 # Max and min densities
plotfreq = 7 # Plotting frequency for the grid
blurf  = 0 # Blur factor (size of Gaussian Filter in pixels)
#blurM  = 10 # Maximal blur factor (with this one, you must be sure stuff converges)
nitpr  = 100 # Max nb of iterations of the exterior iterative method
tolMA  = 1e-2 # Tolerence for the Monge-Ampere equation.
deltaD = .1   # Stagnation criterion for blur factor

M = np.asarray(Image.open('./imageMorphing/1023/examples/merci_pour.png'))
M = M.astype(float)/255

n = np.shape(M)[0]; m = np.shape(M)[1]

M1 = M[:,:,0]; M2 = M[:,:,1]; M3 = M[:,:,2]
Mg  = (M1+M2+M3)/3 # Grayscale
#Mg = M3 # Select only one color
#Mg = M

plt.figure()
plt.imshow(Mg,cmap='gray',vmin=0,vmax=1)
#plt.imsave('./images/bnw.png',Mg,cmap='gray')

# Create grid structure
grid0 = generateGrid( n, m, 1, n, m, 1, .5 )

## Just a small extra structure that describes the rectangular geometry
bounds = SimpleNamespace()
bounds.xmin = 0; bounds.xmax = n # Unit square
bounds.ymin = 0; bounds.ymax = m #

## Display
#Mgdisp = np.transpose(ControlFct0[n-1::-1,0:m])
#plt.figure(); plt.clf()
#plt.pcolormesh(grid0.Y[:,:,0].T,grid0.X[:,:,0].T,Mgdisp,shading='auto',cmap='gray'); plt.title('Target Density'); plt.colorbar()
#plt.axis('equal')
#plt.axis([grid0.ymin, grid0.ymax, grid0.xmin, grid0.xmax])

# Compute display frequency
l1 = np.arange(0,n,plotfreq); l2 = np.arange(0,m,plotfreq)
ltot = l1[:,None] + l2[None,:]*n
ltot = ltot.ravel(order='F')

plt.figure()
s=plt.scatter(grid0.Y.ravel(order='F')[ltot],-grid0.X.ravel(order='F')[ltot],1,color='black',marker='o',linewidths=2)
plt.axis('equal')
plt.axis([grid0.ymin, grid0.ymax, -grid0.xmax, -grid0.xmin])

hermite = False # Pictures are usually not derivable, so Lagrange is often slightly superior to Hermite.
gridm,bluri,_ = blurNMove(grid0,2-Mg,tolMA,deltaD,blurf,amax,amin,nitpr,bounds,True,hermite)

if abs(bluri-blurf) > 1e-6:
   warnings.warn('Algorithm ended with higher blur factor than the target.')

plt.figure()
s=plt.scatter(gridm.Y.ravel(order='F')[ltot],-gridm.X.ravel(order='F')[ltot],1,color='black',marker='o',linewidths=2)
plt.axis('equal')
plt.axis([grid0.ymin, grid0.ymax, -grid0.xmax, -grid0.xmin])

x = gridm.X[:,:,0]; y = gridm.Y[:,:,0]
np.savetxt('./imageMorphing/mat/mymatrix.mat',np.vstack((x,y)),fmt='%16.7e') # Matlab: save(...,'x','y','-ascii')

plt.show()
