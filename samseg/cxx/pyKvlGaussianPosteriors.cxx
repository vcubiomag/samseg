#include "pyKvlGaussianPosteriors.h"

#include <atomic>
#include <cmath>
#include <limits>
#include <numeric>
#include <stdexcept>
#include <thread>
#include "itkConfigure.h"
#if ITK_VERSION_MAJOR >= 5
#include "itkMultiThreaderBase.h"
#else
#include "itkMultiThreader.h"
#endif

static double power(double base, double exponent) {
    return (exponent == 1) ? base : std::pow(base, exponent);
}

py::tuple computeGaussianPosteriors(const DoubleArray &data,
                                    const DoubleArray &classPriors,
                                    const DoubleArray &means,
                                    const DoubleArray &choleskyFactors,
                                    const DoubleArray &scalings,
                                    const DoubleArray &mixtureWeights,
                                    const std::vector<int> &numberOfGaussiansPerClass,
                                    double dataWeight,
                                    double priorWeight) {
    if (data.ndim() != 2 || classPriors.ndim() != 2 || means.ndim() != 2 || choleskyFactors.ndim() != 3) {
        throw std::invalid_argument("data, classPriors and means need 2 dimensions and choleskyFactors 3");
    }
    const size_t numberOfVoxels = data.shape(0);
    const size_t numberOfContrasts = data.shape(1);
    const size_t numberOfClasses = numberOfGaussiansPerClass.size();
    const size_t numberOfGaussians = std::accumulate(numberOfGaussiansPerClass.begin(), numberOfGaussiansPerClass.end(), 0);
    if (static_cast<size_t>(classPriors.shape(0)) != numberOfVoxels || static_cast<size_t>(classPriors.shape(1)) != numberOfClasses) {
        throw std::invalid_argument("classPriors needs a row for every voxel and a column for every class");
    }
    if (static_cast<size_t>(means.shape(0)) != numberOfGaussians || static_cast<size_t>(means.shape(1)) != numberOfContrasts ||
        static_cast<size_t>(choleskyFactors.shape(0)) != numberOfGaussians ||
        static_cast<size_t>(choleskyFactors.shape(1)) != numberOfContrasts ||
        static_cast<size_t>(choleskyFactors.shape(2)) != numberOfContrasts ||
        static_cast<size_t>(scalings.size()) != numberOfGaussians || static_cast<size_t>(mixtureWeights.size()) != numberOfGaussians) {
        throw std::invalid_argument("the parameters of the Gaussians don't match their number or the number of contrasts");
    }

    const double *const dataBuffer = data.data();
    const double *const classPriorsBuffer = classPriors.data();
    const double *const meansBuffer = means.data();
    const double *const choleskyFactorsBuffer = choleskyFactors.data();
    const double *const scalingsBuffer = scalings.data();
    const double *const mixtureWeightsBuffer = mixtureWeights.data();
    double *const posteriors = new double[numberOfVoxels * numberOfGaussians];

    // The log likelihood is summed per block of voxels, and the blocks in their order, so that it
    // does not depend on the number of threads
    const size_t blockSize = 16384;
    const size_t numberOfBlocks = (numberOfVoxels + blockSize - 1) / blockSize;
    std::vector<double> logLikelihoods(numberOfBlocks, 0.0);
    std::atomic<size_t> nextBlock(0);
    auto computeBlocks = [&]() {
        std::vector<double> whitened(numberOfContrasts);
        for (size_t block = nextBlock++; block < numberOfBlocks; block = nextBlock++) {
            const size_t end = std::min(numberOfVoxels, (block + 1) * blockSize);
            double logLikelihood = 0.0;
            for (size_t voxel = block * blockSize; voxel < end; voxel++) {
                const double *const intensities = dataBuffer + voxel * numberOfContrasts;
                const double *const priors = classPriorsBuffer + voxel * numberOfClasses;
                double normalizer = 0.0;
                size_t gaussianNumber = 0;
                for (size_t classNumber = 0; classNumber < numberOfClasses; classNumber++) {
                    // A Gaussian of a class without prior has no posterior whatever its likelihood
                    const bool skip = (priors[classNumber] == 0) && (priorWeight > 0);
                    for (int componentNumber = 0; componentNumber < numberOfGaussiansPerClass[classNumber]; componentNumber++, gaussianNumber++) {
                        double posterior = 0.0;
                        if (!skip) {
                            // Forward substitution with the Cholesky factor gives the Mahalanobis distance
                            const double *const mean = meansBuffer + gaussianNumber * numberOfContrasts;
                            const double *const factor = choleskyFactorsBuffer + gaussianNumber * numberOfContrasts * numberOfContrasts;
                            double squaredMahalanobisDistance = 0.0;
                            for (size_t row = 0; row < numberOfContrasts; row++) {
                                double value = intensities[row] - mean[row];
                                for (size_t column = 0; column < row; column++) {
                                    value -= factor[row * numberOfContrasts + column] * whitened[column];
                                }
                                value /= factor[row * numberOfContrasts + row];
                                whitened[row] = value;
                                squaredMahalanobisDistance += value * value;
                            }
                            const double likelihood = std::exp(squaredMahalanobisDistance * -0.5) * scalingsBuffer[gaussianNumber];
                            posterior = power(likelihood, dataWeight) *
                                        power(mixtureWeightsBuffer[gaussianNumber] * priors[classNumber], priorWeight);
                        }
                        posteriors[voxel + gaussianNumber * numberOfVoxels] = posterior;
                        normalizer += posterior;
                    }
                }
                normalizer += std::numeric_limits<double>::epsilon();
                for (gaussianNumber = 0; gaussianNumber < numberOfGaussians; gaussianNumber++) {
                    posteriors[voxel + gaussianNumber * numberOfVoxels] /= normalizer;
                }
                logLikelihood += std::log(normalizer);
            }
            logLikelihoods[block] = logLikelihood;
        }
    };

#if ITK_VERSION_MAJOR >= 5
    const size_t numberOfThreads = itk::MultiThreaderBase::GetGlobalDefaultNumberOfThreads();
#else
    const size_t numberOfThreads = itk::MultiThreader::GetGlobalDefaultNumberOfThreads();
#endif
    std::vector<std::thread> threads;
    for (size_t threadNumber = 1; threadNumber < std::min(numberOfThreads, numberOfBlocks); threadNumber++) {
        threads.emplace_back(computeBlocks);
    }
    computeBlocks();
    for (std::thread &thread : threads) {
        thread.join();
    }

    const double minLogLikelihood = -std::accumulate(logLikelihoods.begin(), logLikelihoods.end(), 0.0);
    return py::make_tuple(createNumpyArrayFStyle({numberOfVoxels, numberOfGaussians}, posteriors), minLogLikelihood);
}
