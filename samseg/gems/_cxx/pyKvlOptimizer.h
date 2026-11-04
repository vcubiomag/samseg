#ifndef GEMS_PYKVLOPTIMIZER_H
#define GEMS_PYKVLOPTIMIZER_H

#include <map>
#include <sstream>
#include <string>
#include <utility>
#include "kvlAtlasMeshDeformationLBFGSOptimizer.h"
#include "pyKvlMesh.h"
#include "pyKvlCalculator.h"

class KvlOptimizer {
    kvl::AtlasMeshDeformationOptimizer::Pointer optimizer;
public:
    KvlOptimizer(const std::string &typeName,
                 const KvlMesh &mesh,
                 const KvlCostAndGradientCalculator &calculator,
                 const std::map<std::string, double> &arguments){
        if ( typeName[ 0 ] != 'L' )
        {
            throw std::invalid_argument( "Optimizer type not supported." );
        }
        std::cout << "L-BFGS" << std::endl;
        kvl::AtlasMeshDeformationLBFGSOptimizer::Pointer  lbfgsOptimizer
                = kvl::AtlasMeshDeformationLBFGSOptimizer::New();
        optimizer = lbfgsOptimizer;

        // Parse additional options. Format is always [ 'someString', double ]
        for(auto const& arg : arguments){

            const std::string optionName = arg.first;
            const double optionValue = arg.second;

            switch( optionName[ 0 ] )
            {
                case 'V':
                {
                    std::cout << "Verbose: " << optionValue << std::endl;
                    if ( optionValue )
                    {
                        optimizer->SetVerbose( true );
                    }

                    break;
                }
                case 'M':
                {
                    if ( optionName.substr( 0, 8 ) == "MaximalD" )
                    {
                        std::cout << "MaximalDeformationStopCriterion: " << optionValue << std::endl;
                        optimizer->SetMaximalDeformationStopCriterion( optionValue );
                    }
                    else if ( optionName.substr( 0, 8 ) == "MaximumN" )
                    {
                        const int  maximumNumberOfIterations = static_cast< int >( optionValue );
                        std::cout << "MaximumNumberOfIterations: " << maximumNumberOfIterations << std::endl;
                        optimizer->SetMaximumNumberOfIterations( maximumNumberOfIterations );
                    }
                    else
                    {
                        std::ostringstream  errorStream;
                        errorStream << "optionName: " << optionName << " not understood";
                        throw std::invalid_argument( errorStream.str().c_str() );
                    } // End figuring out which "M" you mean

                    break;
                }
                case 'L':
                {
                    std::cout << "LineSearchMaximalDeformationIntervalStopCriterion: " << optionValue << std::endl;
                    optimizer->SetLineSearchMaximalDeformationIntervalStopCriterion( optionValue );
                    break;
                }
                case 'B':
                {
                    const int  maximumMemoryLength = static_cast< int >( optionValue );
                    std::cout << "BFGS-MaximumMemoryLength: " << maximumMemoryLength << std::endl;
                    lbfgsOptimizer->SetMaximumMemoryLength( maximumMemoryLength );
                    break;
                }
                default:
                {
                    std::ostringstream  errorStream;
                    errorStream << "optionName: " << optionName << " not understood";
                    throw std::invalid_argument( errorStream.str().c_str() );
                }
            }

        }
        kvl::AtlasMesh::ConstPointer constMesh = mesh.mesh;
        kvl::AtlasMesh::Pointer mutableMesh = const_cast< kvl::AtlasMesh* >( constMesh.GetPointer() );
        // Pass the mesh and calculator to it
        optimizer->SetMesh( mutableMesh );
        optimizer->SetCostAndGradientCalculator( calculator.calculator );
    }
    std::pair<double, double> StepOptimizer(){
        const double  maximalDeformation = optimizer->Step();
        const double  minLogLikelihoodTimesPrior = optimizer->GetMinLogLikelihoodTimesPrior();
        return {minLogLikelihoodTimesPrior, maximalDeformation};
    }

    void UpdateCalculator( const KvlCostAndGradientCalculator &calculator ){
      optimizer->SetCostAndGradientCalculator( calculator.calculator,
                                               true, false, true );
    }

    void UpdateMesh( const KvlMesh &mesh ){
      kvl::AtlasMesh::ConstPointer constMesh = mesh.mesh;
      kvl::AtlasMesh::Pointer mutableMesh = const_cast< kvl::AtlasMesh* >( constMesh.GetPointer() );
      optimizer->SetMesh( mutableMesh,
                          false, false, true );
    }
};
#endif //GEMS_PYKVLOPTIMIZER_H
