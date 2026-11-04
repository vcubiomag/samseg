import numpy as np

eps = np.finfo( float ).eps


class GMM:
    def __init__(self, numberOfGaussiansPerClass, numberOfContrasts, useDiagonalCovarianceMatrices=True,
                 initialMeans=None, initialVariances=None,
                 initialMixtureWeights=None,
                 initialHyperMeans=None, initialHyperMeansNumberOfMeasurements=None, initialHyperVariances=None,
                 initialHyperVariancesNumberOfMeasurements=None, initialHyperMixtureWeights=None,
                 initialHyperMixtureWeightsNumberOfMeasurements=None ):
        #
        self.numberOfGaussiansPerClass = numberOfGaussiansPerClass
        self.numberOfClasses = len(self.numberOfGaussiansPerClass)
        self.numberOfGaussians = sum(self.numberOfGaussiansPerClass)
        self.numberOfContrasts = numberOfContrasts
        self.useDiagonalCovarianceMatrices = useDiagonalCovarianceMatrices

        self.means = initialMeans
        self.variances = initialVariances
        self.mixtureWeights = initialMixtureWeights

        # Define the hyperparameters
        if initialHyperMeans is None:
            self.hyperMeans = np.zeros((self.numberOfGaussians, self.numberOfContrasts))
        else:
            self.hyperMeans = initialHyperMeans
        if initialHyperMeansNumberOfMeasurements is None:
            self.fullHyperMeansNumberOfMeasurements = np.zeros(self.numberOfGaussians)
        else:
            self.fullHyperMeansNumberOfMeasurements = initialHyperMeansNumberOfMeasurements.copy()
        if initialHyperVariances is None:
            self.hyperVariances = np.tile(np.eye(self.numberOfContrasts), (self.numberOfGaussians, 1, 1))
        else:
            self.hyperVariances = initialHyperVariances
        if initialHyperVariancesNumberOfMeasurements is None:
            self.fullHyperVariancesNumberOfMeasurements = np.zeros(self.numberOfGaussians)
        else:
            self.fullHyperVariancesNumberOfMeasurements = initialHyperVariancesNumberOfMeasurements.copy()
        if initialHyperMixtureWeights is None:
            self.hyperMixtureWeights = np.ones(self.numberOfGaussians)
            for classNumber in range(self.numberOfClasses):
                # mixture weights are normalized (those belonging to one mixture sum to one)
                numberOfComponents = self.numberOfGaussiansPerClass[classNumber]
                gaussianNumbers = np.array(np.sum(self.numberOfGaussiansPerClass[:classNumber]) + \
                                           np.array(range(numberOfComponents)), dtype=np.uint32)
                self.hyperMixtureWeights[gaussianNumbers] /= np.sum(self.hyperMixtureWeights[gaussianNumbers])
        else:
            self.hyperMixtureWeights = initialHyperMixtureWeights
        if initialHyperMixtureWeightsNumberOfMeasurements is None:
            self.fullHyperMixtureWeightsNumberOfMeasurements = np.zeros(self.numberOfClasses)
        else:
            self.fullHyperMixtureWeightsNumberOfMeasurements = initialHyperMixtureWeightsNumberOfMeasurements.copy()

        # Making sure the inverse-Wishart is normalizable (flat or peaked around hyperVariances)
        # requires that hyperVarianceNumberOfMeasurements is not smaller than (numberOfContrasts-1)
        # for any Gaussian. However, in order to prevent numerical errors with near-zero variances
        # (which can happen when almost no voxels are associated with a Gaussian in the EM algorithm,
        # due to e.g., tiny mixture weight), we use (numberOfContrasts-2)+1 instead.
        threshold = (self.numberOfContrasts - 2) + 1 + eps
        self.fullHyperVariancesNumberOfMeasurements[self.fullHyperVariancesNumberOfMeasurements < threshold] = threshold

        self.hyperMeansNumberOfMeasurements = self.fullHyperMeansNumberOfMeasurements.copy()
        self.hyperVariancesNumberOfMeasurements = self.fullHyperVariancesNumberOfMeasurements.copy()
        self.hyperMixtureWeightsNumberOfMeasurements = self.fullHyperMixtureWeightsNumberOfMeasurements.copy()

    def initializeGMMParameters(self, data, classPriors):

        # Initialize the mixture parameters
        self.means = np.zeros((self.numberOfGaussians, self.numberOfContrasts))
        self.variances = np.zeros((self.numberOfGaussians, self.numberOfContrasts, self.numberOfContrasts))
        self.mixtureWeights = np.zeros(self.numberOfGaussians)
        for classNumber in range(self.numberOfClasses):
            # Calculate the global weighted mean and variance of this class, where the weights are given by the prior
            prior = classPriors[:, classNumber]
            mean = data.T @ prior / np.sum(prior)
            tmp = data - mean
            prior = np.expand_dims(prior, 1)
            variance = tmp.T @ (tmp * prior) / np.sum(prior)
            if self.useDiagonalCovarianceMatrices:
                # Force diagonal covariance matrices
                variance = np.diag(np.diag(variance))

            # Based on this, initialize the mean and variance of the individual Gaussian components in this class'
            # mixture model: variances are simply copied from the global class variance, whereas the means are
            # determined by splitting the [ mean-sqrt( variance ) mean+sqrt( variance ) ] domain into equal intervals,
            # the middle of which are taken to be the means of the Gaussians. Mixture weights are initialized to be
            # all equal.

            # This actually creates a mixture model that mimics the single Gaussian quite OK-ish
            numberOfComponents = self.numberOfGaussiansPerClass[classNumber]

            for componentNumber in range(numberOfComponents):
                gaussianNumber = sum(self.numberOfGaussiansPerClass[: classNumber]) + componentNumber
                self.variances[gaussianNumber, :, :] = variance
                intervalSize = 2 * np.sqrt(np.diag(variance)) / numberOfComponents
                self.means[gaussianNumber, :] = (mean - np.sqrt(np.diag(variance)) + intervalSize / 2 +
                                            componentNumber * intervalSize).T
                self.mixtureWeights[gaussianNumber] = 1 / numberOfComponents

    def getGaussianLikelihoods(self, data, mean, variance):

        #
        L = np.linalg.cholesky(variance)
        tmp = np.linalg.solve(L, data.T - mean)
        squaredMahalanobisDistances = np.sum(tmp ** 2, axis=0)
        sqrtDeterminantOfVariance = np.prod(np.diag(L))
        scaling = 1.0 / (2 * np.pi) ** (self.numberOfContrasts / 2) / sqrtDeterminantOfVariance
        gaussianLikelihoods = np.exp(squaredMahalanobisDistances * -0.5) * scaling
        return gaussianLikelihoods.T

    def getGaussianPosteriors(self, data, classPriors, dataWeight=1, priorWeight=1 ):

        #
        numberOfVoxels = data.shape[0]

        gaussianPosteriors = np.zeros((numberOfVoxels, self.numberOfGaussians), order='F')
        for classNumber in range(self.numberOfClasses):
            classPrior = classPriors[:, classNumber]
            numberOfComponents = self.numberOfGaussiansPerClass[classNumber]
            for componentNumber in range(numberOfComponents):
                gaussianNumber = sum(self.numberOfGaussiansPerClass[:classNumber]) + componentNumber
                mean = np.expand_dims(self.means[gaussianNumber, :], 1)
                variance = self.variances[gaussianNumber, :, :]

                gaussianLikelihoods = self.getGaussianLikelihoods(data, mean, variance)
                gaussianPosteriors[:, gaussianNumber] = gaussianLikelihoods**dataWeight \
                                        * ( self.mixtureWeights[gaussianNumber] * classPrior )**priorWeight
        normalizer = np.sum(gaussianPosteriors, axis=1) + eps
        gaussianPosteriors = gaussianPosteriors / np.expand_dims(normalizer, 1)

        minLogLikelihood = -np.sum(np.log(normalizer))

        return gaussianPosteriors, minLogLikelihood


    def fitGMMParameters(self, data, gaussianPosteriors):

        # Means and variances
        for gaussianNumber in range(self.numberOfGaussians):
            posterior = gaussianPosteriors[:, gaussianNumber].reshape(-1, 1)
            hyperMean = np.expand_dims(self.hyperMeans[gaussianNumber, :], 1)
            hyperMeanNumberOfMeasurements = self.hyperMeansNumberOfMeasurements[gaussianNumber]
            hyperVariance = self.hyperVariances[gaussianNumber, :, :]
            hyperVarianceNumberOfMeasurements = self.hyperVariancesNumberOfMeasurements[gaussianNumber]

            mean = (data.T @ posterior + hyperMean * hyperMeanNumberOfMeasurements) \
                   / (np.sum(posterior) + hyperMeanNumberOfMeasurements)
            tmp = data - mean.T
            variance = (tmp.T @ (tmp * posterior) + \
                        hyperMeanNumberOfMeasurements * ((mean - hyperMean) @ (mean - hyperMean).T) + \
                        hyperVariance * hyperVarianceNumberOfMeasurements) \
                       / (np.sum(posterior) + hyperVarianceNumberOfMeasurements)
            if self.useDiagonalCovarianceMatrices:
                # Force diagonal covariance matrices
                variance = np.diag(np.diag(variance))
            self.variances[gaussianNumber, :, :] = variance
            self.means[gaussianNumber, :] = mean.T

        # Mixture weights
        self.mixtureWeights = np.sum(gaussianPosteriors + eps, axis=0)
        for classNumber in range(self.numberOfClasses):
            # mixture weights are normalized (those belonging to one mixture sum to one)
            numberOfComponents = self.numberOfGaussiansPerClass[classNumber]
            gaussianNumbers = np.array(np.sum(self.numberOfGaussiansPerClass[:classNumber]) + \
                                       np.array(range(numberOfComponents)), dtype=np.uint32)

            self.mixtureWeights[gaussianNumbers] += self.hyperMixtureWeights[gaussianNumbers] * \
                                               self.hyperMixtureWeightsNumberOfMeasurements[classNumber]
            self.mixtureWeights[gaussianNumbers] /= np.sum(self.mixtureWeights[gaussianNumbers])

    def evaluateMinLogPriorOfGMMParameters(self):
        #
        minLogPrior = 0
        for gaussianNumber in range(self.numberOfGaussians):
            mean = np.expand_dims(self.means[gaussianNumber, :], 1)
            variance = self.variances[gaussianNumber, :, :]

            hyperMean = np.expand_dims(self.hyperMeans[gaussianNumber, :], 1)
            hyperMeanNumberOfMeasurements = self.hyperMeansNumberOfMeasurements[gaussianNumber]
            hyperVariance = self.hyperVariances[gaussianNumber, :, :]
            hyperVarianceNumberOfMeasurements = self.hyperVariancesNumberOfMeasurements[gaussianNumber]

            # -log N( mean | hyperMean, variance / hyperMeanNumberOfMeasurements )
            L = np.linalg.cholesky(variance)  # variance = L @ L.T
            halfOfLogDetVariance = np.sum(np.log(np.diag(L)))
            tmp = np.linalg.solve(L, mean - hyperMean)
            squaredMahalanobisDistance = np.sum(tmp * tmp)
            minLogPrior += squaredMahalanobisDistance * hyperMeanNumberOfMeasurements / 2 + halfOfLogDetVariance

            # -log IW( variance | hyperVariance * hyperVarianceNumberOfMeasurements,
            #                     hyperVarianceNumberOfMeasurements - numberOfContrasts - 2 )
            #
            hyperL = np.linalg.cholesky(hyperVariance)  # hyperVariance = hyperL @ hyperL.T
            halfOfLogDetHyperVariance = np.sum(np.log(np.diag(hyperL)))
            tmp = np.linalg.solve(L, hyperL)
            minLogPrior += np.trace(tmp @ tmp.T) * hyperVarianceNumberOfMeasurements / 2 + \
                           hyperVarianceNumberOfMeasurements * halfOfLogDetVariance - \
                           (hyperVarianceNumberOfMeasurements - self.numberOfContrasts - 2) * halfOfLogDetHyperVariance

        for classNumber in range(self.numberOfClasses):
            # -log Dir( weights | hyperMixtureWeights * hyperMixtureWeightNumberOfMeasurements + 1 )
            hyperMixtureWeightNumberOfMeasurements = self.hyperMixtureWeightsNumberOfMeasurements[classNumber]
            numberOfComponents = self.numberOfGaussiansPerClass[classNumber]
            for componentNumber in range(numberOfComponents):
                gaussianNumber = sum(self.numberOfGaussiansPerClass[:classNumber]) + componentNumber
                mixtureWeight = self.mixtureWeights[gaussianNumber]
                hyperMixtureWeight = self.hyperMixtureWeights[gaussianNumber]

                # minLogPrior -= hyperMixtureWeight * hyperMixtureWeightNumberOfMeasurements * np.log( mixtureWeight )
                #
                # I'm using Stirling's approximation on the normalizing constant (beta function) just in the same way
                # as in Appendix C of Van Leemput TMI 2009
                minLogPrior += hyperMixtureWeightNumberOfMeasurements * \
                               hyperMixtureWeight * (np.log(hyperMixtureWeight + eps) - np.log(mixtureWeight + eps))

        #
        return minLogPrior

    def downsampledHyperparameters(self, downSamplingFactors):
        self.hyperMeansNumberOfMeasurements = self.fullHyperMeansNumberOfMeasurements / np.prod(downSamplingFactors)
        self.hyperVariancesNumberOfMeasurements = self.fullHyperVariancesNumberOfMeasurements / np.prod(downSamplingFactors)
        self.hyperMixtureWeightsNumberOfMeasurements = self.fullHyperMixtureWeightsNumberOfMeasurements / np.prod(downSamplingFactors)
