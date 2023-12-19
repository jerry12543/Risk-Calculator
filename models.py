import numpy as np


#x: A numpy array of x values.
#y: A numpy array of y values.
def integrate(x, y):
  sum = 0
  for i in range(1, len(x)):
    sum += (x[i] - x[i - 1]) * (y[i] + y[i - 1])/2
  return sum

