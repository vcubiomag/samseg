"""Exercises the samseg surface that SimNIBS CHARM calls.

The Samseg subclass and the Affine setup here mirror how CHARM's SamsegWholeHead and
AffineWholeHead prepare their base classes, which do not initialize themselves.
"""

from pathlib import Path

import numpy as np
import pytest

import samseg
from samseg import gems
from samseg.Affine import Affine, initializationOptions
from samseg.BiasField import BiasField
from samseg.GMM import GMM
from samseg.io import kvlReadCompressionLookupTable, kvlReadSharedGMMParameters
from samseg.ProbabilisticAtlas import ProbabilisticAtlas
from samseg.Samseg import Samseg
from samseg.SamsegUtility import getOptimizationOptions, logTransform, writeImage
from samseg.utilities import Specification, requireNumpyArray
import scipy.ndimage
from samseg.warp_mesh import _rasterizeDeformation

RAS2LPS = np.diag([-1.0, -1.0, 1.0, 1.0])


def write_shifted_copy(source: str, destination: Path, shift_in_ras: float) -> np.ndarray:
    image = gems.KvlImage(source)
    shift = np.eye(4)
    shift[:3, 3] = shift_in_ras
    image_to_world = RAS2LPS @ shift @ RAS2LPS @ image.transform_matrix.as_numpy_array
    image.write(str(destination), gems.KvlTransform(requireNumpyArray(image_to_world)))
    return shift


def test_affine_registration_recovers_known_shift(tmp_path: Path, mni_image: str) -> None:
    shifted = tmp_path / "shifted.nii.gz"
    shift = write_shifted_copy(mni_image, shifted, -10.0)

    registration = gems.KvlAffineRegistration(-100, 10, 0, [0], 0, [4.0], True, 1.0, "b")
    registration.read_images(str(shifted), mni_image)
    registration.initialize_transform()
    registration.register()

    estimated = np.linalg.inv(registration.get_transformation_matrix())
    np.testing.assert_allclose(shift, RAS2LPS @ estimated @ RAS2LPS, atol=1e-3)


def test_affine_registration_rejects_other_interpolators() -> None:
    with pytest.raises(ValueError):
        gems.KvlAffineRegistration(-100, 10, 0, [0], 0, [4.0], True, 1.0, "l")


def test_rigid_registration_writes_aligned_image(tmp_path: Path, mni_image: str) -> None:
    shifted = tmp_path / "shifted.nii.gz"
    write_shifted_copy(mni_image, shifted, -10.0)
    registered = tmp_path / "registered.nii.gz"

    registration = gems.KvlRigidRegistration()
    registration.read_images(str(shifted), mni_image)
    registration.initialize_transform()
    registration.register()
    registration.write_out_result(str(registered))

    fixed = gems.KvlImage(str(shifted)).getImageBuffer()
    result = gems.KvlImage(str(registered)).getImageBuffer()
    assert np.corrcoef(result.ravel(), fixed.ravel())[0, 1] > 0.99


@pytest.mark.parametrize("extension", ["mgz", "nii.gz"])
def test_image_round_trip(tmp_path: Path, cube_image: str, extension: str) -> None:
    image = gems.KvlImage(cube_image)
    path = str(tmp_path / f"image.{extension}")
    image.write(path, image.transform_matrix)

    reread = gems.KvlImage(path)
    np.testing.assert_array_equal(reread.getImageBuffer(), image.getImageBuffer())
    np.testing.assert_allclose(
        reread.transform_matrix.as_numpy_array, image.transform_matrix.as_numpy_array, atol=1e-5
    )


def test_cropping_to_a_smaller_template(tmp_path: Path, noisy_cube_image: str) -> None:
    image = gems.KvlImage(noisy_cube_image)
    template = tmp_path / "template.nii.gz"
    gems.KvlImage(requireNumpyArray(np.zeros((10, 12, 14), dtype=np.float32))).write(
        str(template), image.transform_matrix
    )

    cropped = gems.KvlImage(noisy_cube_image, str(template))

    # The mapped bounding box is one voxel larger than the template on each axis.
    assert cropped.crop_slices == (slice(0, 11, 1), slice(0, 13, 1), slice(0, 15, 1))
    np.testing.assert_array_equal(cropped.getImageBuffer(), image.getImageBuffer()[cropped.crop_slices])


def test_cropping_matches_for_every_file_format(tmp_path: Path, noisy_cube_image: str) -> None:
    image = gems.KvlImage(noisy_cube_image)
    template = tmp_path / "template.nii.gz"
    gems.KvlImage(requireNumpyArray(np.zeros((10, 12, 14), dtype=np.float32))).write(str(template), image.transform_matrix)

    for extension in ("nii", "nii.gz", "mgz"):
        path = str(tmp_path / f"image.{extension}")
        image.write(path, image.transform_matrix)
        cropped = gems.KvlImage(path, str(template))
        np.testing.assert_array_equal(cropped.getImageBuffer(), image.getImageBuffer()[cropped.crop_slices])


def test_reading_again_replaces_the_mesh(cube_atlas: Path) -> None:
    collection = gems.KvlMeshCollection()
    collection.read(str(cube_atlas / "atlas.txt.gz"))
    first = collection.reference_mesh.points
    # Once without anything holding on to the mesh of the first read, and once with
    collection.read(str(cube_atlas / "atlas.txt.gz"))
    held = collection.reference_mesh
    collection.read(str(cube_atlas / "atlas.txt.gz"))
    np.testing.assert_array_equal(held.points, first)
    np.testing.assert_array_equal(collection.reference_mesh.points, first)


def test_image_buffer_conversions(tmp_path: Path) -> None:
    buffer = np.arange(24.0).reshape(2, 3, 4, order="F")
    np.testing.assert_array_equal(gems.KvlImage(buffer).getImageBuffer(), buffer)
    # A C-ordered buffer has to come back with the same indexing, not transposed in memory.
    np.testing.assert_array_equal(gems.KvlImage(np.arange(24.0).reshape(2, 3, 4)).getImageBuffer(),
                                  np.arange(24.0).reshape(2, 3, 4))
    # CHARM's neck adjustment passes (x, y, z, contrast) buffers.
    assert gems.KvlImage(buffer[..., np.newaxis]).getImageBuffer().shape == (2, 3, 4)

    smoothed = gems.KvlImage.smooth_image_buffer(np.ones((8, 8, 8), dtype=np.float32, order="F"), [1.0, 1.0, 1.0])
    np.testing.assert_allclose(smoothed, 1.0, atol=1e-5)

    assert gems.KvlImage(np.zeros((2, 2, 2), dtype=np.float32, order="F")).crop_slices == ()

    # The buffer of an image is a view of it, which stays valid as long as the buffer is around
    view = gems.KvlImage(buffer).getImageBuffer()
    assert not view.flags.writeable
    np.testing.assert_array_equal(view, buffer)


def test_itk_errors_surface_as_python_exceptions() -> None:
    with pytest.raises(RuntimeError):
        gems.KvlImage("/does/not/exist.nii.gz")
    with pytest.raises(RuntimeError):
        gems.KvlMeshCollection().read("/does/not/exist.txt.gz")


def test_mesh_properties(cube_atlas: Path) -> None:
    collection = gems.KvlMeshCollection()
    collection.read(str(cube_atlas / "atlas.txt.gz"))
    collection.k = 0.25
    assert collection.k == pytest.approx(0.25)
    mesh = collection.reference_mesh

    points = mesh.points
    points += 1.0  # CHARM updates the returned arrays in place
    mesh.points = points
    np.testing.assert_array_equal(collection.reference_mesh.points, points)

    # CHARM's background masking assigns nested lists.
    mesh.alphas = [[0.0, 1.0]] * points.shape[0]
    np.testing.assert_array_equal(mesh.alphas, np.tile([0.0, 1.0], (points.shape[0], 1)))

    size = np.array([40, 40, 40])
    assert mesh.rasterize(size, 1).shape == (40, 40, 40)
    assert mesh.rasterize((40, 40, 40)).shape == (40, 40, 40, 2)
    for alias in (mesh.rasterize_atlas, mesh.rasterize_1a, mesh.rasterize_1b):
        np.testing.assert_array_equal(alias(size, 1), mesh.rasterize(size, 1))
    assert mesh.rasterize_values((40, 40, 40), mesh.points).shape == (40, 40, 40, 3)

    before = mesh.points
    mesh.scale(np.array([0.5, 0.5, 0.5]))
    np.testing.assert_allclose(mesh.points, before * 0.5)


def test_mesh_collection_round_trip(tmp_path: Path, cube_atlas: Path) -> None:
    source = gems.KvlMeshCollection()
    source.read(str(cube_atlas / "atlas.txt.gz"))
    path = tmp_path / "copy.txt"
    source.write(str(path))
    assert path.with_suffix(".txt.gz").exists()

    copy = gems.KvlMeshCollection()
    copy.read(str(path))
    np.testing.assert_allclose(copy.reference_mesh.points, source.reference_mesh.points, atol=1e-3)
    np.testing.assert_allclose(copy.reference_mesh.alphas, source.reference_mesh.alphas, atol=1e-3)


def test_get_submesh_adds_boundary_nodes_to_mask(cube_atlas: Path) -> None:
    collection = gems.KvlMeshCollection()
    collection.read(str(cube_atlas / "atlas.txt.gz"))
    mesh = collection.reference_mesh

    mask = np.zeros(mesh.points.shape[0], dtype=bool)
    mask[0] = True
    submesh = mesh.get_submesh(mask)

    assert mask.sum() > 1
    np.testing.assert_array_equal(submesh.points, mesh.points[mask])
    with pytest.raises(TypeError):
        mesh.get_submesh(mask.astype(np.uint8))


def test_rasterizer_interpolates_linearly_and_covers_every_voxel_once(cube_atlas: Path) -> None:
    collection = gems.KvlMeshCollection()
    collection.read(str(cube_atlas / "atlas.txt.gz"))
    mesh = collection.reference_mesh
    points = mesh.points
    size = [int(extent) + 1 for extent in points.max(axis=0)]

    # Voxels exactly on a face belong to the tetrahedron on one side of it, which for the far faces of the mesh is a
    # tetrahedron that doesn't exist. All other voxels must be drawn.
    interior = (slice(0, -1),) * 3

    # A linear function is reproduced exactly, whichever tetrahedron ends up drawing a voxel
    drawn = mesh.rasterize_values(size, points)
    voxels = np.stack(np.meshgrid(*[np.arange(n) for n in size], indexing="ij"), axis=-1)
    np.testing.assert_allclose(drawn[interior], voxels[interior], atol=1e-9)

    mesh.alphas = [[0.0, 1.0]] * points.shape[0]
    assert mesh.rasterize(size, 1)[interior].min() == 65535


def test_cost_visits_every_voxel_exactly_once(cube_atlas: Path) -> None:
    collection = gems.KvlMeshCollection()
    collection.read(str(cube_atlas / "atlas.txt.gz"))
    collection.k = 0.0
    mesh = collection.reference_mesh
    points = mesh.points
    size = tuple(int(extent) + 1 for extent in points.max(axis=0))

    # Move the mesh to where voxels aren't exactly on its faces, and to where they are for the two extremes
    for offset in (0.0, 0.5, 0.123456):
        mesh.points = points * 0.97 + offset
        mesh.alphas = [[1.0]] * points.shape[0]
        voxels = np.arange(np.prod(size), dtype=np.int64)

        # A likelihood of e makes every visit to a voxel add exactly -1 to the cost
        likelihoods = np.full((voxels.size, 1), np.e, dtype=np.float32)
        calculator = gems.KvlCostAndGradientCalculator("AtlasMeshToIntensityImage", [], "Sliding", likelihoods=likelihoods,
                                                       voxelSelection=gems.KvlVoxelSelection(size, voxels))
        visits = -calculator.evaluate_mesh_position(mesh)[0]

        mesh.alphas = [[0.0, 1.0]] * points.shape[0]
        covered = np.count_nonzero(mesh.rasterize(size, 1))
        assert visits == pytest.approx(covered, abs=1e-1)


def sparse_priors(mesh: gems.KvlMesh, shape: tuple) -> tuple:
    mask = np.zeros(shape, dtype=bool)
    mask[5:30, 7:21, 3:35] = True
    voxels = np.flatnonzero(mask.ravel(order="F"))
    return mesh.rasterize_priors(gems.KvlVoxelSelection(shape, voxels)), voxels


def test_rasterize_priors_matches_rasterize_at_the_requested_voxels(cube_atlas: Path) -> None:
    collection = gems.KvlMeshCollection()
    collection.read(str(cube_atlas / "atlas.txt.gz"))
    mesh = collection.reference_mesh
    shape = (40, 40, 40)
    priors, voxels = sparse_priors(mesh, shape)

    # With a weight of one for each intensity, the statistics of a class hold the sum of its priors and intensities
    data = np.ones((voxels.size, 1))
    statistics = priors.compute_class_statistics(data, mesh.alphas.shape[1])

    expected = mesh.rasterize(shape, -1).reshape(-1, mesh.alphas.shape[1], order="F")[voxels] / 65535
    np.testing.assert_allclose(statistics[:, 0], expected.sum(axis=0), rtol=1e-3)


def test_results_do_not_depend_on_the_number_of_threads(cube_atlas: Path, noisy_cube_image: str) -> None:
    image = gems.KvlImage(noisy_cube_image)
    default = gems.getGlobalDefaultNumberOfThreads()
    try:
        results = []
        for threads in (1, 3, 8):
            gems.setGlobalDefaultNumberOfThreads(threads)
            collection = gems.KvlMeshCollection()
            collection.read(str(cube_atlas / "atlas.txt.gz"))
            collection.k = 0.1
            mesh = collection.reference_mesh
            calculator = gems.KvlCostAndGradientCalculator("MutualInformation", [image], "Sliding")
            optimizer = gems.KvlOptimizer("L-BFGS", mesh, calculator, {
                "MaximalDeformationStopCriterion": 0.001,
                "LineSearchMaximalDeformationIntervalStopCriterion": 0.001,
                "BFGS-MaximumMemoryLength": 12,
            })
            for _ in range(5):
                optimizer.step_optimizer()
            results.append((*calculator.evaluate_mesh_position(mesh), mesh.points))
    finally:
        gems.setGlobalDefaultNumberOfThreads(default)

    for cost, gradient, points in results[1:]:
        assert cost == results[0][0]
        np.testing.assert_array_equal(gradient, results[0][1])
        np.testing.assert_array_equal(points, results[0][2])


def test_optimizer_converges_on_a_nonlinear_problem(cube_atlas: Path) -> None:
    collection = gems.KvlMeshCollection()
    collection.read(str(cube_atlas / "atlas.txt.gz"))
    # The deformation prior makes this a nonlinear problem, unlike the quadratic fit to the target positions alone
    collection.k = 0.05
    mesh = collection.reference_mesh
    points = mesh.points
    inside = np.all((points > 0) & (points < 39), axis=1)[:, np.newaxis]
    target = points + 1.5 * np.sin(points * np.pi / 39.0)[:, ::-1] * inside
    calculator = gems.KvlCostAndGradientCalculator("PointSet", [], "Sliding", targetPoints=target + 1e-9)
    optimizer = gems.KvlOptimizer("L-BFGS", mesh, calculator, {
        "MaximalDeformationStopCriterion": 1e-6,
        "LineSearchMaximalDeformationIntervalStopCriterion": 1e-6,
        "BFGS-MaximumMemoryLength": 3,
    })

    start, startGradient = calculator.evaluate_mesh_position(mesh)
    costs = [start]
    while True:
        cost, maximalDeformation = optimizer.step_optimizer()
        if maximalDeformation == 0:
            break
        costs.append(cost)

    # More iterations than the length of the history, so that the oldest entries have been dropped along the way
    assert len(costs) > 8
    assert all(later <= earlier + 1e-9 for earlier, later in zip(costs, costs[1:]))
    assert np.linalg.norm(calculator.evaluate_mesh_position(mesh)[1]) < 1e-2 * np.linalg.norm(startGradient)


def test_folded_mesh_gets_the_sentinel_cost(cube_atlas: Path, cube_image: str) -> None:
    collection = gems.KvlMeshCollection()
    collection.read(str(cube_atlas / "atlas.txt.gz"))
    collection.k = 0.1
    mesh = collection.reference_mesh
    calculator = gems.KvlCostAndGradientCalculator("MutualInformation", [gems.KvlImage(cube_image)], "Affine")
    assert calculator.evaluate_mesh_cost(mesh) == calculator.evaluate_mesh_position(mesh)[0]

    # Mirroring the mesh turns all of its tetrahedra inside out
    mesh.points = mesh.points * [-1.0, 1.0, 1.0]
    cost, gradient = calculator.evaluate_mesh_position(mesh)
    assert cost == np.finfo(np.float64).max
    assert not gradient.any()


def test_gmm_matches_the_textbook_formulas(cube_atlas: Path) -> None:
    collection = gems.KvlMeshCollection()
    collection.read(str(cube_atlas / "atlas.txt.gz"))
    mesh = collection.reference_mesh
    shape = (40, 40, 40)
    classPriors, voxels = sparse_priors(mesh, shape)
    priors = mesh.rasterize(shape, -1).reshape(-1, 2, order="F")[voxels] / 65535
    data = np.random.default_rng(0).normal(size=(voxels.size, 2))

    gmm = GMM([2, 1], 2, False)
    gmm.initializeGMMParameters(data, classPriors)
    gmm.downsampledHyperparameters(np.array([1, 1, 1]))
    statistics, cost = gmm.computePosteriors(data, classPriors)

    densities = np.empty((voxels.size, 3))
    for g in range(3):
        deviations = data - gmm.means[g]
        distances = np.sum(deviations * np.linalg.solve(gmm.variances[g], deviations.T).T, axis=1)
        normalization = 2 * np.pi * np.sqrt(np.linalg.det(gmm.variances[g]))
        densities[:, g] = np.exp(-distances / 2) / normalization * gmm.mixtureWeights[g]
    joint = densities * priors[:, gmm.gaussianClasses]
    posteriors = joint / (joint.sum(axis=1, keepdims=True) + np.finfo(float).eps)
    assert cost == pytest.approx(-np.log(joint.sum(axis=1) + np.finfo(float).eps).sum(), rel=1e-3)

    np.testing.assert_allclose(gmm.getGaussianLikelihoods(data, gmm.means[1], gmm.variances[1]),
                               densities[:, 1] / gmm.mixtureWeights[1], rtol=1e-9)

    likelihoods = gmm.getClassLikelihoods(data)
    assert likelihoods.dtype == np.float32
    np.testing.assert_allclose(likelihoods[:, 0], densities[:, 0] + densities[:, 1], rtol=1e-6)

    gmm.fitGMMParameters(statistics, voxels.size)
    for g in range(3):
        weights = posteriors[:, g]
        total = weights.sum()
        mean = data.T @ weights / total
        deviations = data - mean
        hyper = gmm.hyperVariancesNumberOfMeasurements
        variance = (deviations.T @ (deviations * weights[:, np.newaxis]) + hyper * np.eye(2)) / (total + hyper)
        np.testing.assert_allclose(gmm.means[g], mean, rtol=1e-3, atol=1e-3)
        np.testing.assert_allclose(gmm.variances[g], variance, rtol=1e-3, atol=1e-3)
    np.testing.assert_allclose(gmm.mixtureWeights[:2].sum(), 1.0)


def test_kernels_specialized_on_the_number_of_contrasts_agree_with_the_general_one() -> None:
    rng = np.random.default_rng(0)
    for contrasts in (1, 2, 3, 4):
        data = rng.normal(size=(100, contrasts))
        A = rng.normal(size=(contrasts, contrasts))
        variance = A @ A.T + np.eye(contrasts)
        mean = rng.normal(size=(contrasts, 1))
        deviations = data - mean.T
        distances = np.sum(deviations * np.linalg.solve(variance, deviations.T).T, axis=1)
        expected = np.exp(-distances / 2) / np.sqrt((2 * np.pi) ** contrasts * np.linalg.det(variance))
        np.testing.assert_allclose(GMM([1], contrasts).getGaussianLikelihoods(data, mean, variance), expected, rtol=1e-12)


def test_bias_field_kronecker_operations_match_explicit_matrices() -> None:
    rng = np.random.default_rng(0)
    shape = (9, 7, 11)
    field = BiasField(shape, np.array([4.0, 4.0, 5.0]))
    W0, W1, W2 = field.basisFunctions
    W = np.kron(W2, np.kron(W1, W0))
    numberOfBasisFunctions = W.shape[1]

    coefficients = rng.normal(size=numberOfBasisFunctions)
    field.setBiasFieldCoefficients(coefficients[:, np.newaxis])
    np.testing.assert_allclose(field.getBiasFields()[..., 0].ravel(order="F"), W @ coefficients, atol=1e-12)

    volume = np.asfortranarray(rng.normal(size=shape))
    np.testing.assert_allclose(field._project(volume, field.basisFunctions), W.T @ volume.ravel(order="F"), atol=1e-12)

    weights = np.asfortranarray(rng.uniform(size=shape))
    np.testing.assert_allclose(field._getPrecision(weights), W.T @ (W * weights.ravel(order="F")[:, np.newaxis]), atol=1e-12)


def test_bias_field_fit_recovers_a_known_field(cube_atlas: Path) -> None:
    collection = gems.KvlMeshCollection()
    collection.read(str(cube_atlas / "atlas.txt.gz"))
    mesh = collection.reference_mesh
    shape = (40, 40, 40)
    # With a single class that has all of the prior, the posteriors are all one and the fit a plain least squares
    mesh.alphas = [[1.0]] * mesh.points.shape[0]
    priors, voxels = sparse_priors(mesh, shape)

    field = BiasField(shape, np.array([40.0, 40.0, 40.0]))
    truth = np.random.default_rng(0).normal(size=(np.prod([f.shape[1] for f in field.basisFunctions]), 2))
    field.setBiasFieldCoefficients(truth)
    images = field.getCorrectedData(np.zeros((voxels.size, 2)), voxels) * -1

    # One Gaussian with mean zero: the images are nothing but the bias field
    gmm = GMM([1], 2, False, np.zeros((1, 2)), np.array([[[2.0, 0.5], [0.5, 1.0]]]), np.ones(1))
    gmm.computePosteriors(images, priors, keepPosteriors=True)
    field.fitBiasFieldParameters(images, priors, gmm.means, gmm.variances, voxels, shape)
    np.testing.assert_allclose(field.getCorrectedData(images, voxels), 0.0, atol=1e-4)


def test_visualizer_only_supports_the_null_implementation() -> None:
    visualizer = samseg.initVisualizer(False, False)
    visualizer.show(mesh=None)
    visualizer.plot([1, 2], window_id="plot")
    visualizer.start_movie(window_id="movie")
    visualizer.show_movie(window_id="movie")
    with pytest.raises(NotImplementedError):
        samseg.initVisualizer(True, False)


def test_affine_grid_search_prefers_the_aligned_position(cube_atlas: Path, cube_image: str) -> None:
    affine = Affine(cube_image, str(cube_atlas / "atlas.txt.gz"), str(cube_atlas / "template.nii.gz"))
    affine.setUp(None, 1.0, samseg.initVisualizer(False, False))

    options = initializationOptions(initialPitchAngle=0.0, initialScale=1.0, scalingCenter=[0.0, 0.0, 0.0])
    affine.pitchCenter = options.pitchCenter
    affine.scalingCenter = options.scalingCenter
    affine.initialPitchAngle = options.initialPitchAngle
    affine.initialScale = options.initialScale

    to_image = np.linalg.solve(affine.imageToWorldTransformMatrix, affine.templateImageToWorldTransformMatrix)
    transform = gems.KvlTransform(requireNumpyArray(to_image))
    atlas = ProbabilisticAtlas()
    mesh = atlas.getMesh(affine.meshCollectionFileName, transform=transform, K=0.0)
    positions = atlas.mapPositionsFromSubjectToTemplateSpace(mesh.points, transform)

    *_, best_shift, best_transform = affine.gridSearch(
        mesh, positions, horizontalTableShifts=[-8.0, 0.0, 8.0], initialTableShifts=[[0.0, 0.0, 0.0]]
    )
    assert best_shift == [0.0, 0.0, 0.0]
    np.testing.assert_allclose(best_transform, to_image)


class WholeHeadSamseg(Samseg):
    def __init__(self, image: str, atlas: Path, specifications: dict, optimization: dict) -> None:
        self.visualizer = samseg.initVisualizer(False, False)
        self.probabilisticAtlas = ProbabilisticAtlas()
        self.modelSpecifications = Specification(specifications)
        self.optimizationOptions = getOptimizationOptions(str(atlas), optimization)

        loaded = gems.KvlImage(image)
        self.transform = gems.KvlTransform(requireNumpyArray(np.eye(4)))
        self.voxelSpacing = np.sqrt(np.sum(loaded.transform_matrix.as_numpy_array[:3, :3] ** 2, axis=0))
        buffers = loaded.getImageBuffer()[..., np.newaxis]
        self.mask = buffers[..., 0] > 0
        self.imageBuffers = logTransform(buffers, self.mask)


def test_fit_model_segments_the_cube(tmp_path: Path, cube_atlas: Path, cube_image: str, noisy_cube_image: str) -> None:
    labels, names, colors = kvlReadCompressionLookupTable(str(cube_atlas / "compressionLookupTable.txt"))
    atlas_file = str(cube_atlas / "atlas.txt.gz")
    specifications = {
        "FreeSurferLabels": labels,
        "names": names,
        "colors": colors,
        "atlasFileName": atlas_file,
        "sharedGMMParameters": kvlReadSharedGMMParameters(str(cube_atlas / "sharedGMMParameters.txt")),
        "useDiagonalCovarianceMatrices": False,
        "K": 0.1,
        "biasFieldSmoothingKernelSize": 100,
    }
    optimization = {
        "multiResolutionSpecification": [
            {
                "atlasFileName": atlas_file,
                "targetDownsampledVoxelSpacing": 1.0,
                "maximumNumberOfIterations": 10,
                "estimateBiasField": False,
            }
        ]
    }

    model = WholeHeadSamseg(noisy_cube_image, cube_atlas, specifications, optimization)
    model.fitModel()
    assert len(model.optimizationSummary) == 1

    mesh = model.probabilisticAtlas.getMesh(
        atlas_file,
        model.transform,
        K=0.1,
        initialDeformation=model.deformation,
        initialDeformationMeshCollectionFileName=model.deformationAtlasFileName,
    )
    priors = mesh.rasterize(model.mask.shape, -1)[model.mask] / 65535.0
    data = (model.imageBuffers - model.biasField.getBiasFields(model.mask))[model.mask, :]
    assert isinstance(model.gmm, GMM)

    # The per-Gaussian likelihoods are all CHARM uses of the model to segment, one structure at a time
    joint = np.zeros((data.shape[0], model.gmm.numberOfClasses))
    for g, c in enumerate(model.gmm.gaussianClasses):
        likelihoods = model.gmm.getGaussianLikelihoods(data, model.gmm.means[g], model.gmm.variances[g])
        joint[:, c] += likelihoods * model.gmm.mixtureWeights[g] * priors[:, c]

    segmentation = np.zeros(model.mask.shape, dtype=np.float32, order="F")
    segmentation[model.mask] = np.argmax(joint, axis=1)

    truth = gems.KvlImage(cube_image).getImageBuffer() == 1
    estimated = segmentation == 1
    assert 2.0 * np.sum(truth & estimated) / (np.sum(truth) + np.sum(estimated)) > 0.95

    output = tmp_path / "segmentation.nii.gz"
    everything = tuple(slice(0, n, 1) for n in model.mask.shape)
    writeImage(str(output), segmentation, everything, gems.KvlImage(noisy_cube_image))
    np.testing.assert_array_equal(gems.KvlImage(str(output)).getImageBuffer(), segmentation)


def test_deformation_fills_far_image_boundary_without_searching(cube_atlas: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    collection = gems.KvlMeshCollection()
    collection.read(str(cube_atlas / "atlas.txt.gz"))
    mesh = collection.reference_mesh
    points = mesh.points
    size = [int(extent) + 1 for extent in points.max(axis=0)]

    def fail(*args, **kwargs):
        raise AssertionError("the far boundary should not need a search for the closest voxel")
    monkeypatch.setattr(scipy.ndimage, "distance_transform_edt", fail)

    # Linear in the position, which is what makes the value next to the far boundary a known one
    deformation = np.zeros(points.shape)
    deformation[:, 0] = points[:, 1] * 0.25
    dense = _rasterizeDeformation(mesh, deformation, size)
    assert dense.shape == (*size, 3)
    y = np.arange(size[1], dtype=np.float32) * 0.25
    interiorY = min(size[1] - 2, 3)
    np.testing.assert_allclose(dense[2, interiorY, 2, 0], y[interiorY], atol=1e-5)
    np.testing.assert_allclose(dense[2, -1, 2, 0], y[-2], atol=1e-5)
