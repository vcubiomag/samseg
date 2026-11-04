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
from samseg.GMM import GMM
from samseg.io import kvlReadCompressionLookupTable, kvlReadSharedGMMParameters
from samseg.ProbabilisticAtlas import ProbabilisticAtlas
from samseg.Samseg import Samseg
from samseg.SamsegUtility import getOptimizationOptions, logTransform, writeImage
from samseg.utilities import Specification, requireNumpyArray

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
    posteriors, _ = model.gmm.getGaussianPosteriors(data, priors)
    assert isinstance(model.gmm, GMM)

    segmentation = np.zeros(model.mask.shape, dtype=np.float32, order="F")
    segmentation[model.mask] = np.argmax(posteriors, axis=1)

    truth = gems.KvlImage(cube_image).getImageBuffer() == 1
    estimated = segmentation == 1
    assert 2.0 * np.sum(truth & estimated) / (np.sum(truth) + np.sum(estimated)) > 0.95

    output = tmp_path / "segmentation.nii.gz"
    everything = tuple(slice(0, n, 1) for n in model.mask.shape)
    writeImage(str(output), segmentation, everything, gems.KvlImage(noisy_cube_image))
    np.testing.assert_array_equal(gems.KvlImage(str(output)).getImageBuffer(), segmentation)
