# kulfan_to_coord.py (Python 3 compatible)
__author__ = 'ryanbarr'

import numpy as np
from math import pi, cos, sin, factorial
import matplotlib.pylab as plt
import os, sys, shutil, copy

class CST_shape(object):
    def __init__(self, wl=[-1, -1, -1], wu=[1, 1, 1], dz=0, N=200):
        self.wl = wl
        self.wu = wu
        self.dz = dz
        self.N = N
        self.coord = np.zeros(N)

    def airfoil_coor(self):
        wl = self.wl
        wu = self.wu
        dz = self.dz
        N = self.N

        # Create x coordinate using cosine spacing for better point distribution
        zeta = np.linspace(0, 2 * pi, N)
        x = 0.5 * (1 - np.cos(zeta))
        x = np.sort(x) # Sort x to be ascending

        # N1 and N2 parameters (N1 = 0.5 and N2 = 1 for airfoil shape)
        N1 = 0.5
        N2 = 1
        
        # Find splitting point for upper and lower surfaces
        le_index = np.argmin(x)
        
        xu = x[le_index:]
        xl = np.flip(x[:le_index+1]) # Lower surface goes from TE to LE (1 to 0)

        yu = self.__ClassShape(wu, xu, N1, N2, dz/2.0)
        yl = self.__ClassShape(wl, xl, N1, N2, -dz/2.0)

        # Combine coordinates for plotting (TE -> LE -> TE)
        x_out = np.concatenate((np.flip(xl), xu[1:]))
        y_out = np.concatenate((np.flip(yl), yu[1:]))
        
        self.coord = [x_out, y_out]
        self.__writeToFile(x_out, y_out)
        return self.coord

    def __ClassShape(self, w, x, N1, N2, dz):
        # Class function
        C = x**N1 * (1-x)**N2

        # Shape function; using Bernstein Polynomials
        n = len(w) - 1
        K = np.array([factorial(n)/(factorial(i)*factorial(n-i)) for i in range(n+1)])
        
        S_terms = np.array([w[j]*K[j]*x**j * (1-x)**(n-j) for j in range(n+1)])
        S = np.sum(S_terms, axis=0)

        # Calculate y output
        y = C * S + x * dz
        return y

    def __writeToFile(self, x, y):
        basepath = os.path.dirname(os.path.realpath(__file__))
        airfoil_shape_file = basepath + os.path.sep + 'airfoil_shape.dat'

        with open(airfoil_shape_file, 'w') as coord_file:
            coord_file.write(f'airfoil_shape.dat from CST\n')
            for i in range(len(x)):
                coord_file.write(f'{x[i]:<10.6f}\t{y[i]:<10.6f}\n')

    def inv_airfoil_coor(self, x_in):
        # This function is used by the optimizer. It should return y-coords
        # in the same order as the input x_in.
        wl = self.wl
        wu = self.wu
        dz = self.dz

        N1 = 0.5
        N2 = 1

        # Separate upper and lower surfaces from input coordinates
        le_index = np.argmin(x_in)
        
        # Assuming input is ordered TE -> LE -> TE
        xl_in = x_in[:le_index+1]
        xu_in = x_in[le_index:]

        # Calculate corresponding y-coordinates
        yl = self.__ClassShape(wl, xl_in, N1, N2, -dz/2.0)
        yu = self.__ClassShape(wu, xu_in, N1, N2, dz/2.0)
        
        y_out = np.concatenate((yl, yu[1:])) # Avoid duplicating LE point

        self.coord = [x_in, y_out]
        return self.coord

    def getVar(self):
        return self.wl, self.wu

    def plotting(self):
        x_coor = self.coord[0]
        y_coor = self.coord[1]
        fig, ax = plt.subplots()
        ax.plot(x_coor, y_coor)
        plt.xlabel('x/c')
        plt.ylabel('y/c')
        plt.ylim(ymin=-0.75, ymax=0.75)
        plt.axis('equal')
        ax.spines['right'].set_visible(False)
        ax.spines['top'].set_visible(False)
        ax.yaxis.set_ticks_position('left')
        ax.xaxis.set_ticks_position('bottom')
        plt.show()

if __name__ == '__main__':
    wu = [0.1, 0.2, 0.15, 0.2] # Upper surface weights
    wl = [-0.1, -0.05, -0.1, -0.15] # Lower surface weights
    dz = 0.0 # Trailing edge thickness
    N = 201 # Number of points

    airfoil_CST = CST_shape(wl, wu, dz, N)
    airfoil_CST.airfoil_coor()
    airfoil_CST.plotting()