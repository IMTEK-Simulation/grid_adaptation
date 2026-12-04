# ------------------------------------------------------------------------------
# SaltyFFTbox -- Python translation of the original Matlab/Octave code
# Python translation generated with Claude (Anthropic AI assistant)
# Original authors: Cédric Bellis  <bellis@lma.cnrs-mrs.fr>
#                   Renaud Ferrier <renaud.ferrier@emse.fr>
# Copyright (c) 2024 Cédric Bellis and Renaud Ferrier -- MIT License (see LICENSE)
# If you use SaltyFFTbox for your research, please cite:
#   C. Bellis and R. Ferrier, https://hal.science/hal-04211416v2/
# ------------------------------------------------------------------------------

# Optimal control is fun cause u can make movies with it lol
# Run from the root folder of saltyfftbox_py (as for the Matlab version)

import io
import numpy as np
import matplotlib.pyplot as plt
from PIL import Image
plt.close('all')

plotfreq = 7 # Plotting frequency for the grid
nimg = 50    # Nb of images for the animation

data = np.loadtxt( './imageMorphing/mat/mymatrix.mat' ) # Matlab: load(...,'-ascii')
n = np.shape(data)[1]; m = n # assume picture is squared
x1 = data[0:n,:]; y1 = data[n:2*n,:]

X,Y = np.meshgrid(np.arange(1,n+1),np.arange(1,m+1),indexing='ij') # Reference grid

#data = np.loadtxt( './imageMorphing/mat/myothermatrix.mat' ) # Other picture
#X = data[0:n,:]; Y = data[n:2*n,:]

vx1 = x1-X; vy1 = y1-Y # Displacement vector

# Compute display frequency
l1 = np.arange(0,n,plotfreq); l2 = np.arange(0,m,plotfreq)
ltot = l1[None,:] + l2[:,None]*n # TODO: maybe its l1' and l2
ltot = ltot.ravel(order='F')

xmax = max( np.max(X) , np.max(x1) )
ymax = max( np.max(Y) , np.max(y1) )
xmin = min( np.min(X) , np.min(x1) )
ymin = min( np.min(Y) , np.min(y1) )

# First image
plt.figure()
s = plt.scatter(Y.ravel(order='F')[ltot],-X.ravel(order='F')[ltot],7,color='k',marker='o')
#set(gca,'Color','black')
plt.axis('equal')
plt.axis([ymin, ymax, -xmax, -xmin])

# Second image
plt.figure()
s=plt.scatter(y1.ravel(order='F')[ltot],-x1.ravel(order='F')[ltot],7,color='k',marker='o')
plt.axis('equal')
plt.axis([ymin, ymax, -xmax, -xmin])
plt.axis('off')

plt.close('all') # Sorry, i have to do this, otherwise there is a micmac with the figures somehow...

# Morphing animation
figHandle1 = plt.figure(figsize=(12,12)) # Initialize figure (for the gif)
frames = []
for i in range(1,nimg+1):
   xi = X + (i-1)/(nimg-1) * vx1
   yi = Y + (i-1)/(nimg-1) * vy1

   s=plt.scatter(yi.ravel(order='F')[ltot],-xi.ravel(order='F')[ltot],7,color='k',marker='o')
   plt.axis('equal')
   plt.axis([ymin, ymax, -xmax, -xmin])
   plt.axis('off')
   buf = io.BytesIO(); figHandle1.savefig(buf,format='png'); buf.seek(0) # exportgraphics(...,'Append',true)
   frames.append(Image.open(buf).convert('RGB'))
   plt.clf()

frames[0].save('./imageMorphing/gifs/testAnimated.gif',save_all=True,append_images=frames[1:])
