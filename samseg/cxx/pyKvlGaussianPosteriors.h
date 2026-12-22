#ifndef GEMS_PYKVLGAUSSIANPOSTERIORS_H
#define GEMS_PYKVLGAUSSIANPOSTERIORS_H

#include <vector>
#include "pyKvlNumpy.h"

typedef py::array_t<double, py::array::c_style | py::array::forcecast> DoubleArray;

// Computes, for every voxel, the posterior of each Gaussian of a mixture model in which the
// Gaussians of a class share the prior of that class. Returns the posteriors, with a column per
// Gaussian, and minus the log likelihood of the data.
//
// The covariance of each Gaussian is given by its lower Cholesky factor, and scalings holds
// the normalization constants of the Gaussians.
py::tuple computeGaussianPosteriors(const DoubleArray &data,
                                    const DoubleArray &classPriors,
                                    const DoubleArray &means,
                                    const DoubleArray &choleskyFactors,
                                    const DoubleArray &scalings,
                                    const DoubleArray &mixtureWeights,
                                    const std::vector<int> &numberOfGaussiansPerClass,
                                    double dataWeight,
                                    double priorWeight);

#endif //GEMS_PYKVLGAUSSIANPOSTERIORS_H
