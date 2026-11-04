#include <nanobind/nanobind.h>
#include <nanobind/stl/map.h>
#include <nanobind/stl/pair.h>
#include <nanobind/stl/string.h>
#include <nanobind/stl/vector.h>
#include "itkAffineTransform.h"
#include "itkMultiThreaderBase.h"
#include "itkVersorRigid3DTransform.h"
#include "pyKvlCalculator.h"
#include "pyKvlImage.h"
#include "pyKvlMesh.h"
#include "pyKvlMixture.h"
#include "pyKvlOptimizer.h"
#include "pyKvlTransform.h"
#include "pyKvlRegistration.h"

void setGlobalDefaultNumberOfThreads(int maximumNumberOfThreads){
    itk::MultiThreaderBase::SetGlobalDefaultNumberOfThreads( maximumNumberOfThreads );
}

NB_MODULE(gemsbindings, m) {
    // nanobind aborts the process on exception types that no translator recognizes.
    nb::register_exception_translator([](const std::exception_ptr &exception, void *) {
        try {
            std::rethrow_exception(exception);
        } catch (const itk::ExceptionObject &error) {
            PyErr_SetString(PyExc_RuntimeError, error.what());
        }
    });

    // Property getters default to reference_internal, which ndarray refuses when it already owns its data.
    nb::class_<KvlTransform>(m, "KvlTransform")
            .def(nb::init<const nb::ndarray<const double, nb::shape<4, 4>, nb::f_contig> &>())
            .def_prop_ro("as_numpy_array", &KvlTransform::AsNumpyArray, nb::rv_policy::automatic)
            ;

    nb::class_<KvlImage>(m, "KvlImage")
            .def(nb::init<const std::string &>())
            .def(nb::init<const ImageBuffer &>())
            .def(nb::init<const std::string &, const std::string &>())
            .def_prop_ro("transform_matrix", &KvlImage::GetTransform)
            .def_prop_ro("crop_slices", &KvlImage::GetCropSlices)
            .def("getImageBuffer", &KvlImage::GetImageBuffer)
            .def("write", &KvlImage::Write)
            .def_static("smooth_image_buffer", &KvlImage::smoothImageBuffer)
            ;

    nb::class_<kvl::VoxelSelection>(m, "KvlVoxelSelection")
            .def("__init__", [](kvl::VoxelSelection *self, const std::vector<long> &shape, const nb::ndarray<const std::int64_t, nb::ndim<1>, nb::c_contig> &voxels) {
                new (self) kvl::VoxelSelection({shape[0], shape[1], shape[2]}, voxels.data(), voxels.shape(0));
            }, nb::arg("shape"), nb::arg("voxels"))
            ;

    nb::class_<KvlSparsePriors>(m, "KvlSparsePriors")
            .def("compute_posteriors", &KvlSparsePriors::ComputePosteriors, nb::arg("data").noconvert(), nb::arg("means"),
                 nb::arg("inverseCholeskys"), nb::arg("logScales"), nb::arg("numberOfGaussiansPerClass"), nb::arg("keepPosteriors"))
            .def("compute_class_statistics", &KvlSparsePriors::ComputeClassStatistics, nb::arg("data").noconvert(), nb::arg("numberOfClasses"))
            .def("compute_bias_field_terms", &KvlSparsePriors::ComputeBiasFieldTerms, nb::arg("maskedImages").noconvert(), nb::arg("pairWeights"),
                 nb::arg("weightedMeans"), nb::arg("firstContrasts"), nb::arg("secondContrasts"))
            ;

    m.def("scatter_to_volume", &ScatterToVolume, nb::arg("values").noconvert(), nb::arg("column"), nb::arg("voxels").noconvert(), nb::arg("volume").noconvert());
    m.def("subtract_bias_field", &SubtractBiasField, nb::arg("images").noconvert(), nb::arg("column"), nb::arg("rowCoefficients"), nb::arg("basisFunctions"),
          nb::arg("voxels").noconvert(), nb::arg("data").noconvert());
    m.def("compute_class_likelihoods", &ComputeClassLikelihoods, nb::arg("data").noconvert(), nb::arg("means"), nb::arg("inverseCholeskys"),
          nb::arg("logScales"), nb::arg("numberOfGaussiansPerClass"), nb::arg("likelihoods").noconvert());
    m.def("compute_gaussian_likelihoods", &ComputeGaussianLikelihoods, nb::arg("data"), nb::arg("means"), nb::arg("inverseCholeskys"), nb::arg("logScales"));

    nb::class_<KvlMesh>(m, "KvlMesh")
            .def_prop_rw("points", &KvlMesh::GetPointSet, &KvlMesh::SetPointSet, nb::for_getter(nb::rv_policy::automatic))
            .def_prop_rw("alphas", &KvlMesh::GetAlphas, &KvlMesh::SetAlphas, nb::for_getter(nb::rv_policy::automatic))
            .def("scale", &KvlMesh::Scale)
            .def("rasterize_values", &KvlMesh::RasterizeValues<float>, nb::arg("shape"), nb::arg("values").noconvert())
            .def("rasterize_values", &KvlMesh::RasterizeValues<double>, nb::arg("shape"), nb::arg("values"))
            .def("rasterize", &KvlMesh::RasterizeMesh, nb::arg("shape"), nb::arg("classNumber") = -1)
            .def("rasterize_priors", &KvlMesh::RasterizePriors, nb::arg("voxelSelection"))
            // Writes the boundary nodes it adds back into the caller's mask, so it can't work on a converted copy
            .def("get_submesh", &KvlMesh::GetSubmesh, nb::arg("mask").noconvert(), nb::rv_policy::take_ownership)
            // Aliases to help with profiling
            .def("rasterize_atlas", &KvlMesh::RasterizeMesh, nb::arg("shape"), nb::arg("classNumber") = -1)
            .def("rasterize_1a", &KvlMesh::RasterizeMesh, nb::arg("shape"), nb::arg("classNumber") = -1)
            .def("rasterize_1b", &KvlMesh::RasterizeMesh, nb::arg("shape"), nb::arg("classNumber") = -1)
            ;

    nb::class_<KvlMeshCollection>(m, "KvlMeshCollection")
            .def(nb::init<>())
            .def_prop_rw("k", &KvlMeshCollection::GetK, &KvlMeshCollection::SetK)
            .def_prop_ro("reference_mesh", &KvlMeshCollection::GetReferenceMesh, nb::rv_policy::take_ownership)
            .def("read", &KvlMeshCollection::Read)
            .def("transform", &KvlMeshCollection::Transform)
            .def("write", &KvlMeshCollection::Write)
            ;

    nb::class_<KvlCostAndGradientCalculator>(m, "KvlCostAndGradientCalculator")
            .def(nb::init<const std::string &,
                const std::vector<KvlImage *> &,
                const std::string &,
                const KvlTransform *,
                const LikelihoodMatrix &,
                const nb::object &,
                const Matrix &>(),
                nb::arg("typeName"),
                nb::arg("images"),
                nb::arg("boundaryCondition"),
                nb::arg("transform").none() = nb::none(),
                nb::arg("likelihoods").none() = nb::none(),
                nb::arg("voxelSelection").none() = nb::none(),
                nb::arg("targetPoints").none() = nb::none())
            .def("evaluate_mesh_position", &KvlCostAndGradientCalculator::EvaluateMeshPosition)
            .def("evaluate_mesh_cost", &KvlCostAndGradientCalculator::EvaluateMeshCost)
            // Alias to help with profiling
            .def("evaluate_mesh_position_a", &KvlCostAndGradientCalculator::EvaluateMeshPosition)
            ;

    nb::class_<KvlOptimizer>(m, "KvlOptimizer")
            .def(nb::init<const std::string &, const KvlMesh &, const KvlCostAndGradientCalculator &, const std::map<std::string, double> &>())
            .def("step_optimizer", &KvlOptimizer::StepOptimizer)
            // Alias to help with profiling
            .def("step_optimizer_atlas", &KvlOptimizer::StepOptimizer)
            .def("update_calculator", &KvlOptimizer::UpdateCalculator)
            .def("update_mesh", &KvlOptimizer::UpdateMesh)
            ;

    using RigidRegistration = KvlRegistration<itk::VersorRigid3DTransform<double>>;
    nb::class_<RigidRegistration>(m, "KvlRigidRegistration")
            .def(nb::init<>())
            .def("read_images", &RigidRegistration::ReadImages, nb::arg("fixedImageFileName"), nb::arg("movingImageFileName"))
            .def("initialize_transform", &RigidRegistration::InitializeTransform)
            .def("register", &RigidRegistration::Register)
            .def("write_out_result", &RigidRegistration::WriteOutResults, nb::arg("outputFileName"))
            .def("get_transformation_matrix", &RigidRegistration::GetFinalTransformation)
            ;

    using AffineRegistration = KvlRegistration<itk::AffineTransform<double, 3>>;
    nb::class_<AffineRegistration>(m, "KvlAffineRegistration")
            .def(nb::init<double,
                int,
                int,
                const std::vector<double> &,
                double,
                const std::vector<double> &,
                bool,
                double,
                const std::string &>(),
                nb::arg("translationScale"),
                nb::arg("numberOfIterations"),
                nb::arg("numberOfHistogramBins"),
                nb::arg("shrinkScales"),
                nb::arg("backgroundGrayLevel"),
                nb::arg("smoothingSigma"),
                nb::arg("useCenterOfMassInitialization"),
                nb::arg("samplingRate"),
                nb::arg("interpolator"))
            .def("read_images", &AffineRegistration::ReadImages, nb::arg("fixedImageFileName"), nb::arg("movingImageFileName"))
            .def("initialize_transform", &AffineRegistration::InitializeTransform)
            .def("register", &AffineRegistration::Register)
            .def("write_out_result", &AffineRegistration::WriteOutResults, nb::arg("outputFileName"))
            .def("get_transformation_matrix", &AffineRegistration::GetFinalTransformation)
            ;

    m.def("setGlobalDefaultNumberOfThreads", &setGlobalDefaultNumberOfThreads, "Sets the maximum number of threads for ITK.");
    m.def("getGlobalDefaultNumberOfThreads", []() { return itk::MultiThreaderBase::GetGlobalDefaultNumberOfThreads(); });
}
