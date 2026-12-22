#include "kvlAtlasMeshQuantizedMultiAlphaDrawer.h"

#include "kvlTetrahedronInteriorIterator.h"


namespace kvl
{

//
//
//
AtlasMeshQuantizedMultiAlphaDrawer
::AtlasMeshQuantizedMultiAlphaDrawer()
{
  m_Image = 0; 
}  



//
//
//
AtlasMeshQuantizedMultiAlphaDrawer
::~AtlasMeshQuantizedMultiAlphaDrawer()
{
}  



//
//
//
bool
AtlasMeshQuantizedMultiAlphaDrawer
::RasterizeTetrahedron( const AtlasMesh* mesh, 
                        AtlasMesh::CellIdentifier tetrahedronId,
                        int threadNumber )
{
  // Retrieve everything we need to know 
  AtlasMesh::CellAutoPointer  cell;
  mesh->GetCell( tetrahedronId, cell );

  AtlasMesh::CellType::PointIdIterator  pit = cell->PointIdsBegin();
  const AtlasMesh::PointIdentifier  id0 = *pit;
  ++pit;
  const AtlasMesh::PointIdentifier  id1 = *pit;
  ++pit;
  const AtlasMesh::PointIdentifier  id2 = *pit;
  ++pit;
  const AtlasMesh::PointIdentifier  id3 = *pit;
  
  AtlasMesh::PointType p0;
  AtlasMesh::PointType p1;
  AtlasMesh::PointType p2;
  AtlasMesh::PointType p3;
  mesh->GetPoint( id0, &p0 );
  mesh->GetPoint( id1, &p1 );
  mesh->GetPoint( id2, &p2 );
  mesh->GetPoint( id3, &p3 );

  const AtlasAlphasType&  alphasInVertex0 = mesh->GetPointData()->ElementAt( id0 ).m_Alphas;
  const AtlasAlphasType&  alphasInVertex1 = mesh->GetPointData()->ElementAt( id1 ).m_Alphas;
  const AtlasAlphasType&  alphasInVertex2 = mesh->GetPointData()->ElementAt( id2 ).m_Alphas;
  const AtlasAlphasType&  alphasInVertex3 = mesh->GetPointData()->ElementAt( id3 ).m_Alphas;
  
  // Only interpolate the classes that occur in this tetrahedron
  TetrahedronInteriorIterator< ImageType::PixelType >  it( m_Image, p0, p1, p2, p3 );
  const int  numberOfClasses = alphasInVertex0.Size();
  std::vector< bool >  isInTetrahedron( numberOfClasses );
  for ( int classNumber = 0; classNumber < numberOfClasses; classNumber++ )
    {
    isInTetrahedron[ classNumber ] = ( alphasInVertex0[ classNumber ] != 0 || alphasInVertex1[ classNumber ] != 0 || 
                                       alphasInVertex2[ classNumber ] != 0 || alphasInVertex3[ classNumber ] != 0 );
    if ( isInTetrahedron[ classNumber ] )
      {
      it.AddExtraLoading( alphasInVertex0[ classNumber ], 
                          alphasInVertex1[ classNumber ], 
                          alphasInVertex2[ classNumber ], 
                          alphasInVertex3[ classNumber ] );
      }
    }

  // Loop over all voxels within the tetrahedron and do The Right Thing  
  const itk::SizeValueType  numberOfVoxels = m_Image->GetBufferedRegion().GetNumberOfPixels();
  for ( ; !it.IsAtEnd(); ++it )
    {
    ImageType::PixelType*  pixel = &( it.Value() );
    int classIdx = 0;
    for ( int classNumber = 0; classNumber < numberOfClasses; classNumber++, pixel += numberOfVoxels )
      {
      float  probability = 0.0f;
      if ( isInTetrahedron[ classNumber ] )
        {
        probability = it.GetExtraLoadingInterpolatedValue( classIdx );
        if ( probability < 0 )
          {
          probability = 0.0f;
          }
        else if ( probability > 1 )
          {
          probability = 1.0f;
          }
        classIdx++;
        }
        
      *pixel = static_cast< ImageType::PixelType >( probability * 65535 + .5 );
      }
    }
    
  return true;
}
  

} // End namespace kvl
