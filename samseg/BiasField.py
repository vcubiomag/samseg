import numpy as np
import scipy.linalg

from samseg import gems


class BiasField:
    def __init__(self, imageSize, smoothingKernelSize):
        self.fullBasisFunctions = self.getBiasFieldBasisFunctions(imageSize, smoothingKernelSize)
        self.basisFunctions = [functions.copy() for functions in self.fullBasisFunctions]
        self.coefficients = None
        self._pairwiseBasisFunctions = None

    @staticmethod
    def _project(volume, matrices):
        # Computes W' * volume(:) with W = matrices[2] \kron matrices[1] \kron matrices[0]. The transpose of an
        # F-ordered volume is C-contiguous, so axis 0, whose reduction shrinks the data the most, needs no copy.
        # The result is the F-order flattening of the projected tensor.
        n0, n1, n2 = volume.shape
        projected = (volume.T.reshape(-1, n0) @ matrices[0]).reshape(n2, n1, -1)
        projected = matrices[1].T @ projected
        return (matrices[2].T @ projected.reshape(n2, -1)).ravel()

    @staticmethod
    def _backproject(coefficients, matrices):
        # Computes W * coefficients, the mirror image of _project. The result is F-ordered.
        M0, M1, M2 = (functions.shape[1] for functions in matrices)
        n0, n1, n2 = (functions.shape[0] for functions in matrices)
        expanded = matrices[2] @ coefficients.reshape(M2, -1)
        expanded = matrices[1] @ expanded.reshape(n2, M1, M0)
        return (expanded.reshape(-1, M0) @ matrices[0].T).reshape(n2, n1, n0).T

    def _getPrecision(self, weights):
        # Computes W' * diag( weights ) * W. Pointwise products of each pair of basis functions turn this into a single
        # projection. These products are symmetric in the two basis functions, so only the unique ones go through it.
        if self._pairwiseBasisFunctions is None:
            self._pairwiseBasisFunctions = []
            uniquePairs = []
            for functions in self.basisFunctions:
                M = functions.shape[1]
                first, second = np.triu_indices(M)
                self._pairwiseBasisFunctions.append(functions[:, first] * functions[:, second])
                pairs = np.empty((M, M), dtype=int)
                pairs[first, second] = pairs[second, first] = np.arange(first.size)
                uniquePairs.append(pairs)
            # For each pair of 3-D basis functions, the position of its product in the projected tensor
            M0, M1, M2 = (pairs.shape[0] for pairs in uniquePairs)
            size = M0 * M1 * M2
            i2, i1, i0 = np.unravel_index(np.arange(size), (M2, M1, M0))
            positions = (uniquePairs[2][np.ix_(i2, i2)], uniquePairs[1][np.ix_(i1, i1)], uniquePairs[0][np.ix_(i0, i0)])
            self._uniquePairPositions = np.ravel_multi_index(positions, (uniquePairs[2].max() + 1, uniquePairs[1].max() + 1, uniquePairs[0].max() + 1))
        return self._project(weights, self._pairwiseBasisFunctions)[self._uniquePairPositions]

    def getBiasFieldBasisFunctions(self, imageSize, smoothingKernelSize):
        # Our bias model is a linear combination of a set of basis functions. We are using so-called
        # "DCT-II" basis functions, i.e., the lowest few frequency components of the Discrete Cosine
        # Transform.
        biasFieldBasisFunctions = []
        for N, delta in zip(imageSize, smoothingKernelSize):
            M = int(np.ceil(N / delta)) + 1
            Nvirtual = (M - 1) * delta
            scaling = np.full(M, np.sqrt(2 / Nvirtual))
            scaling[0] /= np.sqrt(2)
            frequencies = (np.arange(N) + 0.5) * np.pi / Nvirtual
            biasFieldBasisFunctions.append(np.cos(np.outer(frequencies, np.arange(M))) * scaling)
        return biasFieldBasisFunctions

    def getBiasFields(self, mask=None):
        numberOfContrasts = self.coefficients.shape[-1]
        imageSize = tuple(functions.shape[0] for functions in self.basisFunctions)
        biasFields = np.zeros(imageSize + (numberOfContrasts,), order='F')
        for contrastNumber in range(numberOfContrasts):
            biasField = self._backproject(self.coefficients[:, contrastNumber], self.basisFunctions)
            biasFields[:, :, :, contrastNumber] = biasField if mask is None else biasField * mask
        return biasFields

    def getCorrectedData(self, maskedImages, voxels, data=None):
        # The (voxels x contrasts) images at the given F-order voxel indices minus the bias fields, optionally in an
        # existing array to save reallocating it
        if data is None:
            data = np.empty_like(maskedImages)
        W0, W1, W2 = self.basisFunctions
        for contrastNumber, coefficients in enumerate(self.coefficients.T):
            expanded = W2 @ coefficients.reshape(W2.shape[1], -1)
            rowCoefficients = W1 @ expanded.reshape(W2.shape[0], W1.shape[1], W0.shape[1])
            gems.subtract_bias_field(maskedImages, contrastNumber, rowCoefficients, W0, voxels, data)
        return data

    def fitBiasFieldParameters(self, maskedImages, priors, means, variances, voxels, imageSize):
        # Bias field correction: implements Eq. 8 in the paper
        #    Van Leemput, "Automated Model-based Bias Field Correction of MR Images of the Brain", IEEE TMI 1999
        numberOfContrasts = means.shape[1]
        numberOf3DBasisFunctions = np.prod([functions.shape[1] for functions in self.basisFunctions])
        systemSize = numberOf3DBasisFunctions * numberOfContrasts

        def contrastRange(contrast):
            return slice(contrast * numberOf3DBasisFunctions, (contrast + 1) * numberOf3DBasisFunctions)

        # precisions are symmetric, so only the upper triangle of contrast pairs needs its weights and lhs block
        precisions = np.linalg.inv(variances)
        firstContrasts, secondContrasts = np.triu_indices(numberOfContrasts)
        numberOfPairs = firstContrasts.size
        terms = priors.compute_bias_field_terms(np.ascontiguousarray(maskedImages), np.ascontiguousarray(precisions[:, firstContrasts, secondContrasts]),
                                                np.einsum('gij,gj->gi', precisions, means), firstContrasts.tolist(), secondContrasts.tolist())

        lhs = np.empty((systemSize, systemSize))
        rhs = np.empty(systemSize)
        volume = np.zeros(imageSize, order='F')
        for pair, (contrast1, contrast2) in enumerate(zip(firstContrasts, secondContrasts)):
            gems.scatter_to_volume(terms, pair, voxels, volume)
            block = self._getPrecision(volume)
            lhs[contrastRange(contrast1), contrastRange(contrast2)] = block
            lhs[contrastRange(contrast2), contrastRange(contrast1)] = block.T

        for contrast in range(numberOfContrasts):
            gems.scatter_to_volume(terms, numberOfPairs + contrast, voxels, volume)
            rhs[contrastRange(contrast)] = self._project(volume, self.basisFunctions)

        # The system is the normal equations of a weighted least-squares problem, so symmetric positive definite
        solution = scipy.linalg.solve(lhs, rhs, assume_a='pos', check_finite=False)
        self.coefficients = solution.reshape((numberOfContrasts, numberOf3DBasisFunctions)).T

    def setBiasFieldCoefficients(self, coefficients):
        self.coefficients = coefficients

    def downSampleBasisFunctions(self, downSamplingFactors):
        self.basisFunctions = [functions[::factor].copy() for functions, factor in zip(self.fullBasisFunctions, downSamplingFactors)]
        self._pairwiseBasisFunctions = None
