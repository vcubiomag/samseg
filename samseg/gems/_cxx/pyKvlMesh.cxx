#include "kvlAtlasMesh.h"
#include <itkImageRegionConstIterator.h>
#include "itkMacro.h"
#include "pyKvlMesh.h"
#include "vnl/vnl_det.h"
#include "itkCellInterface.h"
#include "kvlAtlasMeshAlphaDrawer.h"
#include "kvlAtlasMeshMultiAlphaDrawer.h"
#include "kvlAtlasMeshValueDrawer.h"


#define XYZ_DIMENSIONS 3

KvlMesh::KvlMesh(MeshPointer &aMesh) {
    mesh = aMesh;
}

NumpyArray<double> KvlMesh::GetPointSet() const {
    return PointSetToNumpy(mesh->GetPoints());
}

NumpyArray<double> KvlMesh::GetAlphas() const {
    return AlphasToNumpy(mesh->GetPointData());
}

void KvlMesh::SetPointSet(const Matrix &source) {
    PointSetPointer points = const_cast<PointSetPointer>(mesh->GetPoints());
    CopyNumpyToPointSet(points, source);
}

void KvlMesh::SetAlphas(const nb::object &source) {
    // Callers assign nested lists as well as arrays, and ndarray casters only accept array-like objects.
    nb::object array = nb::module_::import_("numpy").attr("asarray")(source, nb::arg("dtype") = "float64");
    PointDataPointer alphas = const_cast<PointDataPointer>(mesh->GetPointData());
    CopyNumpyToPointDataSet(alphas, nb::cast<Matrix>(array));
}

void TransformMeshPoints(MeshPointer mesh, const double *scaleFactor) {
    PointSetPointer points = const_cast<PointSetPointer>(mesh->GetPoints());
    for (auto pointsIterator = points->Begin(); pointsIterator != points->End(); ++pointsIterator) {
        for (int xyzIndex = 0; xyzIndex < XYZ_DIMENSIONS; xyzIndex++) {
            pointsIterator.Value()[xyzIndex] *= scaleFactor[xyzIndex];
        }
    }
}

void TransformCellData(MeshPointer mesh, const double *scaling) {
    // Also the reference position of the mesh has changed. Note, however, that we don't
    // actually have access to the original reference position, only some sufficient
    // statistics calculated from it. In particular, we have only the three first columns
    // of the matrix Z = inv( X ) = inv( [ p0 p1 p2 p3; 1 1 1 1 ] ). The transformed
    // position Xtrans is given by
    //
    //     Xtrans = diag( scaling[0] scaling[ 1 ] scaling[ 2 ] 1 ) * X + [ translation[ 0 ] translation[ 1 ] translation[ 2 ] 1 ]'
    //
    // but since we'll also end up calculating the upper 3x3 matrix of Ytrans * Ztrans
    // (with Y the equivalent of X but in the deformed mesh)
    // to evaluate the deformation penatly, we can safely drop the translation part.
    // In short, we will calculate the first 3 columns of the matrix
    //
    //    Ztrans = inv( diag( scaling[0] scaling[ 1 ] scaling[ 2 ] 1 ) * X )
    //
    //           = Z * diag( 1/scaling[0] 1/scaling[1] 1/scaling[2] 1 )
    //
    // which is given by multiplying each column i of Z with a factor 1/scaling[i]
    //
    kvl::AtlasMesh::CellDataContainer* cellData = const_cast<kvl::AtlasMesh::CellDataContainer*>(mesh->GetCellData());
    for ( kvl::AtlasMesh::CellDataContainer::Iterator  it = cellData->Begin();
          it != mesh->GetCellData()->End(); ++it )
    {
        it.Value().m_ReferenceVolumeTimesK *= ( scaling[ 0 ] * scaling[ 1 ] * scaling[ 2 ] );

        it.Value().m_Z11 /= scaling[ 0 ];
        it.Value().m_Z21 /= scaling[ 0 ];
        it.Value().m_Z31 /= scaling[ 0 ];
        it.Value().m_Z41 /= scaling[ 0 ];

        it.Value().m_Z12 /= scaling[ 1 ];
        it.Value().m_Z22 /= scaling[ 1 ];
        it.Value().m_Z32 /= scaling[ 1 ];
        it.Value().m_Z42 /= scaling[ 1 ];

        it.Value().m_Z13 /= scaling[ 2 ];
        it.Value().m_Z23 /= scaling[ 2 ];
        it.Value().m_Z33 /= scaling[ 2 ];
        it.Value().m_Z43 /= scaling[ 2 ];
    }
}

void KvlMesh::Scale(const SCALE_3D &scaling) {
    auto scaleShape = scaling.size();
    double scaleFactor[XYZ_DIMENSIONS];
    if(scaleShape == 1) {
        scaleFactor[0] = scaleFactor[1] = scaleFactor[2] = scaling[0];
    } else if (scaleShape == 3) {
        for(int xyzIndex=0; xyzIndex < XYZ_DIMENSIONS; xyzIndex++) {
            scaleFactor[xyzIndex] = scaling[xyzIndex];
        }
    } else {
        itkExceptionMacro("mesh scaling dimensions must be either 1 or 3 not " << scaleShape);
    }
    TransformMeshPoints(mesh, scaleFactor);
    TransformCellData(mesh, scaleFactor);
}

KvlMeshCollection::KvlMeshCollection() {
    meshCollection = kvl::AtlasMeshCollection::New();
}

void KvlMeshCollection::Read(const std::string &meshCollectionFileName) {
    if (!meshCollection->Read(meshCollectionFileName.c_str())) {
        itkExceptionMacro("Couldn't read mesh collection from file " << meshCollectionFileName);
    }
    std::cout << "Read mesh collection: " << meshCollectionFileName << std::endl;
}

void ApplyTransformToMeshes(MeshCollectionPointer meshCollection, const TransformPointer transform)
{
    meshCollection->Transform( -1, transform );
    for ( unsigned int i = 0; i < meshCollection->GetNumberOfMeshes(); i++ )
    {
        meshCollection->Transform( i, transform );
    }
}

void ReverseTetrahedronSidedness(MeshCollectionPointer meshCollection) {
    //std::cout << "Careful here: the applied transformation will turn positive tetrahedra into negative ones." << std::endl;
    //std::cout << transform->GetMatrix().GetVnlMatrix() << std::endl;
    //std::cout << " determinant: " << determinant << std::endl;
    //std::cout << "Starting to swap the point assignments of each tetrahedron..." << std::endl;
    kvl::AtlasMesh::CellsContainer* cells = meshCollection-> GetCells();

    for ( kvl::AtlasMesh::CellsContainer::Iterator  cellIt = cells->Begin();
          cellIt != meshCollection->GetCells()->End(); ++cellIt )
    {
        kvl::AtlasMesh::CellType*  cell = cellIt.Value();

        if( cell->GetType() != kvl::AtlasMesh::CellType::TETRAHEDRON_CELL )
        {
            continue;
        }

        // Swap points assigned to first two vertices. This will readily turn negative tetrahedra
        //into positives ones.
        kvl::AtlasMesh::CellType::PointIdIterator  pit = cell->PointIdsBegin();
        const kvl::AtlasMesh::PointIdentifier  p0Id = *pit;
        ++pit;
        const kvl::AtlasMesh::PointIdentifier  p1Id = *pit;

        pit = cell->PointIdsBegin();
        *pit = p1Id;
        ++pit;
        *pit = p0Id;
    } // End loop over all tetrahedra

}

void KvlMeshCollection::Transform(const KvlTransform &kvlTransform) {
    auto transform = kvlTransform.GetTransform();
    ApplyTransformToMeshes(meshCollection, transform);
    const float  determinant = vnl_det( transform->GetMatrix().GetVnlMatrix() );
    if (determinant < 0) {
        ReverseTetrahedronSidedness(meshCollection);
    }
}


void KvlMeshCollection::Write(const std::string &meshCollectionFileName) {
    if (!meshCollection->Write(meshCollectionFileName.c_str())) {
        itkExceptionMacro("Couldn't write mesh collection to file " << meshCollectionFileName);
    }
    std::cout << "Wrote mesh collection: " << meshCollectionFileName << std::endl;
}

void KvlMeshCollection::SetK(double k) {
    meshCollection->SetK(k);
}

double KvlMeshCollection::GetK() const {
    return meshCollection->GetK();
}

KvlMesh *KvlMeshCollection::GetReferenceMesh() {
    MeshPointer mesh = meshCollection->GetReferenceMesh();
    return new KvlMesh(mesh);
}

NumpyArray<uint16_t> KvlMesh::RasterizeMesh(const std::vector<size_t> &size, int classNumber) {
    // Some typedefs
    typedef kvl::AtlasMeshAlphaDrawer::ImageType  AlphaImageType;
    typedef AlphaImageType::SizeType  SizeType;
    typedef kvl::AtlasMeshMultiAlphaDrawer::ImageType  MultiAlphasImageType;

    // Retrieve input arguments
    kvl::AtlasMesh::ConstPointer constMesh = static_cast< const kvl::AtlasMesh* >( mesh );
    SizeType imageSize;
    for ( int i = 0; i < 3; i++ )
    {
        imageSize[ i ] = size[i];
    }

    if ( classNumber >= 0 )
    {
        // Rasterize the specified prior. If the class number is 0, then pre-fill everything
        // so that parts not overlayed by the mesh are still considered to the background
        kvl::AtlasMeshAlphaDrawer::Pointer  alphaDrawer = kvl::AtlasMeshAlphaDrawer::New();
        alphaDrawer->SetRegions( imageSize );
        alphaDrawer->SetClassNumber( classNumber );
        if ( classNumber == 0 )
        {
            ( const_cast< AlphaImageType* >( alphaDrawer->GetImage() ) )->FillBuffer( 1.0 );
        }
        alphaDrawer->Rasterize( mesh );

        std::vector<size_t> shape = {imageSize[ 0 ], imageSize[ 1 ], imageSize[ 2 ]};
        auto const buffer = new uint16_t[shape[0]*shape[1]*shape[2]];
        auto data = buffer;

        itk::ImageRegionConstIterator< AlphaImageType >
                it( alphaDrawer->GetImage(),
                    alphaDrawer->GetImage()->GetBufferedRegion() );
        for ( ;!it.IsAtEnd(); ++it, ++data )
        {
            float  probability = it.Value();
            if ( probability < 0 )
            {
                probability = 0.0f;
            }
            else if ( probability > 1 )
            {
                probability = 1.0f;
            }
            *data = static_cast< unsigned short >( probability * 65535 + .5 );
        }
        return createNumpyArrayFStyle(shape, buffer);

    }
    else
    {
        // Rasterize all priors simultaneously
        const unsigned int  numberOfClasses = mesh->GetPointData()->Begin().Value().m_Alphas.Size();

        kvl::AtlasMeshMultiAlphaDrawer::Pointer  drawer = kvl::AtlasMeshMultiAlphaDrawer::New();
        drawer->SetRegions( imageSize );
        drawer->Rasterize( mesh );
        MultiAlphasImageType::ConstPointer  alphasImage = drawer->GetImage();

        std::vector<size_t> shape = {imageSize[ 0 ], imageSize[ 1 ], imageSize[ 2 ], numberOfClasses};

        auto const buffer = new uint16_t[shape[0]*shape[1]*shape[2]*shape[3]];
        auto data = buffer;

        for ( int classNumber = 0; classNumber < numberOfClasses; classNumber++ )
        {
            // Loop over all voxels
            itk::ImageRegionConstIterator< MultiAlphasImageType >  alphasIt( alphasImage,
                                                                             alphasImage->GetBufferedRegion() );
            for ( ;!alphasIt.IsAtEnd(); ++alphasIt, ++data )
            {
                float  probability = 0.0f;
                if ( alphasIt.Value().sum() == 0 )
                {
                    // Outside of mesh so not computed
                }
                else
                {
                    probability = alphasIt.Value()[ classNumber ];
                    if ( probability < 0 )
                    {
                        probability = 0.0f;
                    }
                    else if ( probability > 1 )
                    {
                        probability = 1.0f;
                    }
                } // End test if outside mesh area

                *data = static_cast< uint16_t >( probability * 65535 + .5 );
            }
        } // End loop over all labels
        return createNumpyArrayFStyle(shape, buffer);
    }  // End test if rasterizing one prior or all priors simultaneously

}


NumpyArray<double> KvlMesh::RasterizeValues(std::vector<size_t> size, const nb::ndarray<const double, nb::c_contig> &values) {

    int nframes = (values.ndim() > 1) ? values.shape(1) : 1;
    
    // get mesh
    kvl::AtlasMesh::ConstPointer constMesh = static_cast< const kvl::AtlasMesh* >( mesh );

    // make value drawer
    typedef kvl::AtlasMeshValueDrawer ValueDrawer;
    ValueDrawer::Pointer valueDrawer = kvl::AtlasMeshValueDrawer::New();

    // set image size
    ValueDrawer::ImageType::SizeType imageSize;
    for (int i = 0; i < 3; i++) imageSize[i] = size[i];
    valueDrawer->SetRegions(imageSize, nframes);
    
    // set values and rasterize
    valueDrawer->SetValues(values.data());
    valueDrawer->Rasterize(mesh);

    // copy to numpy array
    double * const buffer = new double[size[0] * size[1] * size[2] * nframes];
    double * data = buffer;
    for (int frame = 0 ; frame < nframes ; frame++) {
        itk::ImageRegionConstIterator<ValueDrawer::ImageType> it(valueDrawer->GetImage(), valueDrawer->GetImage()->GetBufferedRegion());
        for ( ; !it.IsAtEnd(); ++it, ++data ) *data = it.Value()[frame];
    }

    if (nframes > 1) size.push_back(nframes);
    return createNumpyArrayFStyle(size, buffer);
}


NumpyArray<double> PointSetToNumpy(PointSetConstPointer points) {
    const unsigned int numberOfNodes = points->Size();
    auto *data = new double[numberOfNodes * XYZ_DIMENSIONS];
    auto dataIterator = data;
    for (auto pointsIterator = points->Begin(); pointsIterator != points->End(); ++pointsIterator) {
        for (int xyzAxisSelector = 0; xyzAxisSelector < XYZ_DIMENSIONS; xyzAxisSelector++) {
            *dataIterator++ = pointsIterator.Value()[xyzAxisSelector];
        }
    }
    return createNumpyArrayCStyle({numberOfNodes, XYZ_DIMENSIONS}, data);
}

void CopyNumpyToPointSet(PointSetPointer points, const Matrix &source) {
    const unsigned int currentNumberOfNodes = points->Size();
    const unsigned int sourceNumberOfNodes = source.shape(0);
    const unsigned int sourceXYZDimensions = source.shape(1);
    if (sourceXYZDimensions != 3) {
        itkGenericExceptionMacro("source points must have 3 coordinates not " << sourceXYZDimensions);
    }
    if (sourceNumberOfNodes != currentNumberOfNodes) {
        itkGenericExceptionMacro(
                "source point count of "
                        << sourceNumberOfNodes
                        << " not equal to mesh point count of "
                        << currentNumberOfNodes
        );
    }
    unsigned int pointIndex = 0;
    for (auto pointsIterator = points->Begin(); pointsIterator != points->End(); ++pointsIterator, ++pointIndex) {
        for (int xyzAxisSelector = 0; xyzAxisSelector < XYZ_DIMENSIONS; xyzAxisSelector++) {
            pointsIterator.Value()[xyzAxisSelector] = source(pointIndex, xyzAxisSelector);
        }
    }
}

void CreatePointSetFromNumpy(PointSetPointer targetPoints, const Matrix &source) {

    const unsigned int sourceNumberOfNodes = source.shape(0);
    const unsigned int sourceXYZDimensions = source.shape(1);
    if (sourceXYZDimensions != 3) {
        itkGenericExceptionMacro("source points must have 3 coordinates not " << sourceXYZDimensions);
    }
    for (unsigned int pointIndex = 0; pointIndex < sourceNumberOfNodes; ++pointIndex) {
        kvl::AtlasMesh::PointType  point;
        for (int xyzAxisSelector = 0; xyzAxisSelector < XYZ_DIMENSIONS; xyzAxisSelector++) {
            point[xyzAxisSelector] = source(pointIndex, xyzAxisSelector);
        }
        targetPoints->InsertElement( targetPoints->Size(), point );
    }
}

NumpyArray<double> AlphasToNumpy(PointDataConstPointer alphas) {
    const unsigned int numberOfNodes = alphas->Size();
    const unsigned int numberOfLabels = alphas->Begin().Value().m_Alphas.Size();
    auto *data = new double[numberOfNodes * numberOfLabels];
    auto dataIterator = data;
    for (auto alphasIterator = alphas->Begin(); alphasIterator != alphas->End(); ++alphasIterator) {
        for (int label = 0; label < numberOfLabels; label++) {
            *dataIterator++ = alphasIterator.Value().m_Alphas[label];
        }
    }
    return createNumpyArrayCStyle({numberOfNodes, numberOfLabels}, data);
}

void CopyNumpyToPointDataSet(PointDataPointer destinationAlphas, const Matrix &source)
{
    const unsigned int currentNumberOfNodes = destinationAlphas->Size();
    const unsigned int sourceNumberOfNodes = source.shape(0);
    const unsigned int numberOfLabels = source.shape(1);
    if (sourceNumberOfNodes != currentNumberOfNodes) {
        itkGenericExceptionMacro(
                "source data point count of "
                        << sourceNumberOfNodes
                        << " not equal to mesh point count of "
                        << currentNumberOfNodes
        );
    }
    if (numberOfLabels <= 0) {
        itkGenericExceptionMacro("source data have positive number of labels not " << numberOfLabels);
    }
    unsigned int pointIndex = 0;
    for (auto alphasIterator = destinationAlphas->Begin(); alphasIterator != destinationAlphas->End(); ++alphasIterator, ++pointIndex) {
        kvl::AtlasAlphasType  alphas( numberOfLabels );
        for (int label = 0; label < numberOfLabels; label++) {
            alphas[label] = source(pointIndex, label);
        }
        alphasIterator.Value().m_Alphas = alphas;
    }
}


KvlMesh* KvlMesh::GetSubmesh( const nb::ndarray<bool, nb::ndim<1>> &mask ) {

  const unsigned int  numberOfMeshNodes = mesh->GetPoints()->Size();
  const unsigned int  maskNumberOfNodes = mask.shape( 0 );
  if ( numberOfMeshNodes != maskNumberOfNodes )
    {
    itkGenericExceptionMacro( "Numbe of nodes in mask not compatible with number of nodes in mesh (" 
                              << maskNumberOfNodes << " vs. " << numberOfMeshNodes << ")" );
    }
    
  // Collect a list of points that the mask indicates should be included    
  std::set< kvl::AtlasMesh::PointIdentifier >  initialPointIds;
  int  pointNumber = 0;
  for ( auto it = mesh->GetPoints()->Begin(); it != mesh->GetPoints()->End(); 
        ++it, ++pointNumber ) 
    {
    if ( mask( pointNumber ) )
      {
      initialPointIds.insert( it.Index() );
      }
    }
    
  
  // Build a list of tetrahedra that are attached to these nodes. At the same
  // time, create a simple lookup table to converts the original cellIds into
  // new cellIds (without gaps) in our new mesh 
  std::map< kvl::AtlasMesh::CellIdentifier, int >  tetIdLookupTable;
  mesh->BuildCellLinks();
  const kvl::AtlasMesh::CellLinksContainer::ConstPointer  cellLinks = mesh->GetCellLinks();
  for ( auto pointIt = initialPointIds.begin(); pointIt != initialPointIds.end(); ++pointIt )
    {
    // Loop over all the tetrahedra attached to this point  
    const std::set< kvl::AtlasMesh::CellIdentifier >&  cells 
                                                       = cellLinks->ElementAt( *pointIt );
    for ( auto cellIt = cells.begin(); cellIt != cells.end(); ++cellIt )
      {
      //  
      const kvl::AtlasMesh::CellIdentifier  cellId = *cellIt;
      const kvl::AtlasMesh::CellType*  cell = mesh->GetCells()->ElementAt( cellId );
      if ( cell->GetType() != kvl::AtlasMesh::CellType::TETRAHEDRON_CELL )
        {
        //  
        continue;  
        }
        
      // OK, we're having a tetrahedron. Add it to our list if not already there
      if ( tetIdLookupTable.find( cellId ) == tetIdLookupTable.end() )
        {
        const int  counter = tetIdLookupTable.size();
        tetIdLookupTable[ cellId ] = counter;
        }
      
      } // End loop over cells/tets
  
    } // End loop over points
  

  // The tetrahedra will have extra points (not in the original mask) attached to them.
  // These should also be part of our new mesh.
  std::set< kvl::AtlasMesh::PointIdentifier >  extraPointIds;
  for ( auto tetIt = tetIdLookupTable.begin(); tetIt != tetIdLookupTable.end(); ++tetIt )
    {
    //  
    const kvl::AtlasMesh::CellType*  tet = mesh->GetCells()->ElementAt( tetIt->first );
  
  
    // Loop over all points in tet
    for ( auto pit = tet->PointIdsBegin(); pit != tet->PointIdsEnd(); ++pit )
      {
      const kvl::AtlasMesh::PointIdentifier  pointId = *pit;
        
      if ( initialPointIds.find( pointId ) == initialPointIds.end() )
        {
        // Found a new, extra point  
        extraPointIds.insert( pointId );
        }
      } // End loop over all points in tet
      
    } // End loop over all tets  
    
    
  // Build a look-up table converting the pointIds of all the relevant points in the 
  // original mesh into a new pointId numbering system (without gaps) in our new mesh.
  std::map< kvl::AtlasMesh::PointIdentifier, int >  pointIdLookupTable;
  std::set< kvl::AtlasMesh::PointIdentifier >  mergedPointIds( initialPointIds );
  mergedPointIds.insert( extraPointIds.begin(), extraPointIds.end() );
  for ( auto it = mergedPointIds.begin(); it != mergedPointIds.end(); ++it )
    {
    const int  counter = pointIdLookupTable.size();
    pointIdLookupTable[ *it ] = counter;
    }
  
  
  // Copy points and pointData   
  kvl::AtlasMesh::PointsContainer::Pointer  subPoints =  kvl::AtlasMesh::PointsContainer::New();
  kvl::AtlasMesh::PointDataContainer::Pointer  subPointData 
                                                      = kvl::AtlasMesh::PointDataContainer::New();
  for ( auto pointIt = pointIdLookupTable.begin(); pointIt != pointIdLookupTable.end(); ++pointIt )
    {
    subPoints->InsertElement( pointIt->second, mesh->GetPoints()->ElementAt( pointIt->first ) );
    subPointData->InsertElement( pointIt->second, mesh->GetPointData()->ElementAt( pointIt->first ) );
    }
    
    
  // Same for cells and cellData
  kvl::AtlasMesh::CellsContainer::Pointer  subCells = kvl::AtlasMesh::CellsContainer::New();
  kvl::AtlasMesh::CellDataContainer::Pointer  subCellData = kvl::AtlasMesh::CellDataContainer::New();
  for ( auto tetIt = tetIdLookupTable.begin(); tetIt != tetIdLookupTable.end(); ++tetIt )
    {
    // Create new tet cell  
    typedef itk::TetrahedronCell< kvl::AtlasMesh::CellType >  TetrahedronCell;
    kvl::AtlasMesh::CellAutoPointer  newCell;
    newCell.TakeOwnership( new TetrahedronCell );
    const kvl::AtlasMesh::CellType*  tet = mesh->GetCells()->ElementAt( tetIt->first );

    int  localId = 0;
    for ( auto pit = tet->PointIdsBegin(); pit != tet->PointIdsEnd(); ++pit, ++localId )
      {
      const kvl::AtlasMesh::PointIdentifier  pointId = *pit;
      newCell->SetPointId( localId, pointIdLookupTable[ pointId ] );
      }

    // Insert new cell  
    subCells->InsertElement( tetIt->second, newCell.ReleaseOwnership() );
  
    // Also copy cell data
    subCellData->InsertElement( tetIt->second, mesh->GetCellData()->ElementAt( tetIt->first ) );

    } // End loop over tets
  
  
  // Last but not least: the extra points introduced because they are part of boundary tets
  // need to be set to immobile. Finding them is easy because their pointNumber exceeds the
  // original number of points
  for ( auto pointIt = extraPointIds.begin(); pointIt != extraPointIds.end(); ++pointIt )
    {
    const int  pointNumber = pointIdLookupTable[ *pointIt ];  
    subPointData->ElementAt( pointNumber ).m_CanMoveX = false;
    subPointData->ElementAt( pointNumber ).m_CanMoveY = false;
    subPointData->ElementAt( pointNumber ).m_CanMoveZ = false;
    }  
  
  
  // The original mask will not yet have the extra points in it -- add back as
  // feedback to the user
  pointNumber = 0;
  for ( auto it = mesh->GetPoints()->Begin(); it != mesh->GetPoints()->End(); 
        ++it, ++pointNumber ) 
    {
    if ( pointIdLookupTable.find( it.Index() ) != pointIdLookupTable.end() )
      {
      mask( pointNumber ) = true;
      }
    }
  
  
  // Finally, create a mesh
  kvl::AtlasMesh::Pointer  subMesh = kvl::AtlasMesh::New();
  subMesh->SetPoints( subPoints );
  subMesh->SetPointData( subPointData );
  subMesh->SetCells( subCells );
  subMesh->SetCellData( subCellData );


  //
  kvl::AtlasMesh::ConstPointer  tmp = subMesh.GetPointer();
  return new KvlMesh( tmp );
  
}

