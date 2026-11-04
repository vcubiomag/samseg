#ifndef GEMS_PYKVLCALCULATOR_H
#define GEMS_PYKVLCALCULATOR_H

#include <stdexcept>
#include <string>
#include <utility>
#include <vector>
#include "kvlAtlasMeshPositionCostAndGradientCalculator.h"
#include "kvlAtlasMeshToIntensityImageCostAndGradientCalculator.h"
#include "kvlMutualInformationCostAndGradientCalculator.h"
#include "kvlAtlasMeshToPointSetCostAndGradientCalculator.h"
#include "pyKvlImage.h"
#include "pyKvlMesh.h"

class KvlCostAndGradientCalculator {

public:
    kvl::AtlasMeshPositionCostAndGradientCalculator::Pointer calculator;

    KvlCostAndGradientCalculator(const std::string &typeName,
                                 const std::vector<KvlImage *> &images,
                                 const std::string &boundaryCondition,
                                 const KvlTransform *transform,
                                 const Matrix &means,
                                 const nb::ndarray<const double, nb::ndim<3>> &variances,
                                 const nb::ndarray<const float, nb::ndim<1>> &mixtureWeights,
                                 const std::vector<int> &numberOfGaussiansPerClass,
                                 const Matrix &targetPoints
    ){
        if (typeName == "AtlasMeshToIntensityImage") {

            if (!means.is_valid() || !variances.is_valid() || !mixtureWeights.is_valid()) {
                throw std::invalid_argument("AtlasMeshToIntensityImage requires means, variances and mixtureWeights.");
            }

            const int  numberOfGaussians = means.shape(0);
            const int  numberOfContrasts  = means.shape(1);

            std::vector< vnl_vector< double > >  means_converted;
            for ( int gaussianNumber = 0; gaussianNumber < numberOfGaussians; gaussianNumber++ ) {
                vnl_vector< double >  mean_converted( numberOfContrasts, 0.0f );

                for ( int contrastNumber = 0; contrastNumber < numberOfContrasts; contrastNumber++ ) {
                    mean_converted[ contrastNumber ] = means(gaussianNumber, contrastNumber);
                }
                means_converted.push_back( mean_converted );
            }
            std::vector< vnl_matrix< double > >  variances_converted;
            for ( int gaussianNumber = 0; gaussianNumber < numberOfGaussians; gaussianNumber++ ) {
                vnl_matrix< double >  variance( numberOfContrasts, numberOfContrasts, 0.0f );
                for ( int row = 0; row < numberOfContrasts; row++ ) {
                  for ( int col = 0; col < numberOfContrasts; col++ ) {
                    variance[ row ][ col ] = variances(gaussianNumber, row, col);
                    }
                  }
                  variances_converted.push_back( variance );
            }
            std::vector< double >  mixtureWeights_converted( numberOfGaussians, 0.0f );
            for ( int gaussianNumber = 0; gaussianNumber < numberOfGaussians; gaussianNumber++ ) {
                mixtureWeights_converted[gaussianNumber] = mixtureWeights(gaussianNumber);
            }

            std::vector< ImageType::ConstPointer> images_converted;
            for(auto image: images){
                ImageType::ConstPointer constImage = static_cast< const ImageType* >( image->m_image.GetPointer() );
                images_converted.push_back( constImage );
            }

            kvl::AtlasMeshToIntensityImageCostAndGradientCalculator::Pointer myCalculator = kvl::AtlasMeshToIntensityImageCostAndGradientCalculator::New();
            myCalculator->SetImages( images_converted );
            myCalculator->SetParameters( means_converted, variances_converted, mixtureWeights_converted, numberOfGaussiansPerClass );
            calculator = myCalculator;

        } else if (typeName == "MutualInformation") {

            kvl::MutualInformationCostAndGradientCalculator::Pointer myCalculator = kvl::MutualInformationCostAndGradientCalculator::New();
            myCalculator->SetImage( images[ 0 ]->m_image );
            calculator = myCalculator;

        } else if (typeName == "PointSet") {

            if (!targetPoints.is_valid()) {
                throw std::invalid_argument("PointSet requires targetPoints.");
            }

            kvl::AtlasMeshToPointSetCostAndGradientCalculator::Pointer myCalculator = kvl::AtlasMeshToPointSetCostAndGradientCalculator::New();
            kvl::AtlasMesh::PointsContainer::Pointer alphaTargetPoints = kvl::AtlasMesh::PointsContainer::New();
            CreatePointSetFromNumpy(alphaTargetPoints, targetPoints);
            myCalculator->SetTargetPoints( alphaTargetPoints );
            calculator = myCalculator;

        } else {
            throw std::invalid_argument("Calculator type not supported.");
        }

        // Specify the correct type of boundary condition
        switch( boundaryCondition[ 0 ] )
        {
            case 'S':
            {
                std::cout << "SLIDING" << std::endl;
                calculator->SetBoundaryCondition( kvl::AtlasMeshPositionCostAndGradientCalculator::SLIDING );

                if ( transform )
                {
                    TransformType::ConstPointer  constTransform = static_cast< const TransformType* >( transform->m_transform.GetPointer() );
                    calculator->SetMeshToImageTransform( constTransform );
                }
                break;
            }
            case 'A':
            {
                std::cout << "AFFINE" << std::endl;
                calculator->SetBoundaryCondition( kvl::AtlasMeshPositionCostAndGradientCalculator::AFFINE );
                break;
            }
            default:
            {
                throw std::invalid_argument( "Boundary condition type not supported." );
            }
        }
    }

    std::pair<double, NumpyArray<double>> EvaluateMeshPosition(const KvlMesh &mesh) {
        calculator->Rasterize( mesh.mesh );
        const double cost = calculator->GetMinLogLikelihoodTimesPrior();
        kvl::AtlasPositionGradientContainerType::ConstPointer gradient = calculator->GetPositionGradient();

        const size_t numberOfNodes = gradient->Size();
        auto const data = new double[numberOfNodes*3];
        auto data_it = data;
        for ( kvl::AtlasPositionGradientContainerType::ConstIterator  it = gradient->Begin();
              it != gradient->End(); ++it )
        {
            *data_it++ = it.Value()[0];
            *data_it++ = it.Value()[1];
            *data_it++ = it.Value()[2];
        }
        return {cost, createNumpyArrayCStyle<double>({numberOfNodes, 3}, data)};
    };
};

#endif //GEMS_PYKVLCALCULATOR_H
