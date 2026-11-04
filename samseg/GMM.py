import numpy as np

from samseg import gems

eps = np.finfo(float).eps


class GMM:
    def __init__(self, numberOfGaussiansPerClass, numberOfContrasts, useDiagonalCovarianceMatrices=True,
                 initialMeans=None, initialVariances=None, initialMixtureWeights=None):
        self.numberOfGaussiansPerClass = numberOfGaussiansPerClass
        self.numberOfClasses = len(numberOfGaussiansPerClass)
        self.numberOfGaussians = sum(numberOfGaussiansPerClass)
        self.numberOfContrasts = numberOfContrasts
        self.useDiagonalCovarianceMatrices = useDiagonalCovarianceMatrices

        self.means = initialMeans
        self.variances = initialVariances
        self.mixtureWeights = initialMixtureWeights

        self.gaussianClasses = np.repeat(np.arange(self.numberOfClasses), numberOfGaussiansPerClass)
        self.classOffsets = np.concatenate(([0], np.cumsum(numberOfGaussiansPerClass, dtype=int)))[:-1]

        # Making sure the inverse-Wishart is normalizable (flat or peaked around hyperVariances)
        # requires that hyperVarianceNumberOfMeasurements is not smaller than (numberOfContrasts-1)
        # for any Gaussian. However, in order to prevent numerical errors with near-zero variances
        # (which can happen when almost no voxels are associated with a Gaussian in the EM algorithm,
        # due to e.g., tiny mixture weight), we use (numberOfContrasts-2)+1 instead.
        self.fullHyperVariancesNumberOfMeasurements = (numberOfContrasts - 2) + 1 + eps
        self.hyperVariancesNumberOfMeasurements = self.fullHyperVariancesNumberOfMeasurements

    def _getDensityParameters(self, means, variances, mixtureWeights):
        # What the mixture kernels need: the means, the inverses of the Cholesky factors of the variances, and the log
        # of everything multiplying the exponential of each Gaussian
        L = np.linalg.cholesky(variances)
        logScales = (-0.5 * self.numberOfContrasts * np.log(2 * np.pi)
                     - np.sum(np.log(np.diagonal(L, axis1=1, axis2=2)), axis=1) + np.log(mixtureWeights))
        return np.ascontiguousarray(means), np.ascontiguousarray(np.linalg.inv(L)), logScales

    def _unpackStatistics(self, statistics):
        # statistics is ( groups x [ sum of weights, sum of weighted intensities, sums of weighted intensity products ] )
        first, second = np.triu_indices(self.numberOfContrasts)
        quadratic = np.zeros((statistics.shape[0], self.numberOfContrasts, self.numberOfContrasts))
        quadratic[:, first, second] = statistics[:, 1 + self.numberOfContrasts:]
        quadratic[:, second, first] = statistics[:, 1 + self.numberOfContrasts:]
        return statistics[:, 0], statistics[:, 1:1 + self.numberOfContrasts], quadratic

    def _forceDiagonal(self, variances):
        return variances * np.eye(self.numberOfContrasts) if self.useDiagonalCovarianceMatrices else variances

    def initializeGMMParameters(self, data, classPriors):
        numberOfComponents = np.asarray(self.numberOfGaussiansPerClass)

        # Calculate the global weighted mean and variance of each class, where the weights are given by the prior
        totals, linear, quadratic = self._unpackStatistics(
            classPriors.compute_class_statistics(np.ascontiguousarray(data), self.numberOfClasses))
        classMeans = linear / totals[:, np.newaxis]
        classVariances = self._forceDiagonal(
            quadratic / totals[:, np.newaxis, np.newaxis] - classMeans[:, :, np.newaxis] * classMeans[:, np.newaxis, :])

        # Based on this, initialize the mean and variance of the individual Gaussian components in each class'
        # mixture model: variances are simply copied from the global class variance, whereas the means are
        # determined by splitting the [ mean-sqrt( variance ) mean+sqrt( variance ) ] domain into equal intervals,
        # the middle of which are taken to be the means of the Gaussians. Mixture weights are initialized to be
        # all equal. This actually creates a mixture model that mimics the single Gaussian quite OK-ish.
        classes = self.gaussianClasses
        standardDeviations = np.sqrt(np.diagonal(classVariances, axis1=1, axis2=2))[classes]
        components = (np.arange(self.numberOfGaussians) - self.classOffsets[classes])[:, np.newaxis]
        intervalSizes = 2 * standardDeviations / numberOfComponents[classes, np.newaxis]
        self.variances = classVariances[classes]
        self.means = classMeans[classes] - standardDeviations + intervalSizes * (components + 0.5)
        self.mixtureWeights = 1.0 / numberOfComponents[classes]

    def getGaussianLikelihoods(self, data, mean, variance):
        return gems.compute_gaussian_likelihoods(np.ascontiguousarray(data),
                                                 *self._getDensityParameters(np.reshape(mean, (1, -1)), variance[np.newaxis], np.ones(1)))

    def computePosteriors(self, data, classPriors, keepPosteriors=False):
        # The E-step: returns the sufficient statistics to pass to fitGMMParameters and the minus log-likelihood
        minLogLikelihood, statistics = classPriors.compute_posteriors(
            data, *self._getDensityParameters(self.means, self.variances, self.mixtureWeights),
            self.numberOfGaussiansPerClass, keepPosteriors)
        return statistics, minLogLikelihood

    def getClassLikelihoods(self, data, likelihoods=None):
        # P( data | class ) as a (voxels x classes) matrix, optionally in an existing one to save reallocating it
        if likelihoods is None:
            likelihoods = np.empty((data.shape[0], self.numberOfClasses), dtype=np.float32)
        gems.compute_class_likelihoods(data, *self._getDensityParameters(self.means, self.variances, self.mixtureWeights),
                                       self.numberOfGaussiansPerClass, likelihoods)
        return likelihoods

    def fitGMMParameters(self, statistics, numberOfVoxels):
        totals, linear, quadratic = self._unpackStatistics(statistics)
        hyperMeasurements = self.hyperVariancesNumberOfMeasurements

        self.means = linear / totals[:, np.newaxis]
        scatter = quadratic - totals[:, np.newaxis, np.newaxis] * self.means[:, :, np.newaxis] * self.means[:, np.newaxis, :]
        self.variances = self._forceDiagonal((scatter + np.eye(self.numberOfContrasts) * hyperMeasurements)
                                             / (totals + hyperMeasurements)[:, np.newaxis, np.newaxis])

        # mixture weights are normalized (those belonging to one mixture sum to one)
        mixtureWeights = totals + numberOfVoxels * eps
        self.mixtureWeights = mixtureWeights / np.add.reduceat(mixtureWeights, self.classOffsets)[self.gaussianClasses]

    def evaluateMinLogPriorOfGMMParameters(self):
        # -log IW( variance | hyperVariance * hyperVarianceNumberOfMeasurements,
        #                     hyperVarianceNumberOfMeasurements - numberOfContrasts - 2 )
        # with an identity hyperVariance, plus the log-determinant term of the (flat) prior on the means
        L = np.linalg.cholesky(self.variances)
        halfOfLogDetVariances = np.sum(np.log(np.diagonal(L, axis1=1, axis2=2)), axis=1)
        hyperMeasurements = self.hyperVariancesNumberOfMeasurements
        traces = np.sum(np.linalg.inv(L) ** 2, axis=(1, 2))
        return np.sum(halfOfLogDetVariances + traces * hyperMeasurements / 2 + hyperMeasurements * halfOfLogDetVariances)

    def downsampledHyperparameters(self, downSamplingFactors):
        self.hyperVariancesNumberOfMeasurements = self.fullHyperVariancesNumberOfMeasurements / np.prod(downSamplingFactors)
