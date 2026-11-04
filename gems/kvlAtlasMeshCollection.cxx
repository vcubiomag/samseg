#include "kvlAtlasMeshCollection.h"

#include <sstream>
#include "itk_zlib.h"

#include "vnl/vnl_inverse.h"
#include "vnl/vnl_matrix_fixed.h"



namespace kvl
{


//
//
//
AtlasMeshCollection
::AtlasMeshCollection()
{
  m_PointParameters = 0;
  m_Cells = 0;
  m_ReferenceTetrahedronInfos = 0;
  m_ReferencePosition = 0;
  m_K = 10;

  
}



//
//
//
AtlasMeshCollection
::~AtlasMeshCollection()
{

  // Clean up cells if no-one is using them anymore. First clear the cached meshes,
  // so that we don't accidentally think someone else is still using the cells.
  m_Meshes.clear();
  if ( m_Cells )
    {
    if ( m_Cells->GetReferenceCount() == 1 ) 
      {
      
      AtlasMesh::CellsContainer::Iterator cellIt  = m_Cells->Begin();
      while( cellIt != m_Cells->End() )
        {
        delete cellIt.Value();
        ++cellIt; 
        }
      
      }
         
    }

}




//
//
//
void 
AtlasMeshCollection
::PrintSelf( std::ostream& os, itk::Indent indent ) const
{



}

//
//
// 
AtlasMesh::ConstPointer
AtlasMeshCollection
::GetReferenceMesh() const
{
  // Construct an atlas mesh
  AtlasMesh::Pointer  mesh = AtlasMesh::New();
  mesh->SetPoints( m_ReferencePosition );
  mesh->SetCells( m_Cells );
  mesh->SetPointData( m_PointParameters );
  mesh->SetCellData( const_cast< CellDataContainerType* >( this->GetReferenceTetrahedronInfos() ) );

  return mesh.GetPointer();
}

//
//
//
/*!
  \fn const AtlasMeshCollection::CellDataContainerType* AtlasMeshCollection::GetReferenceTetrahedronInfos()
  \brief Returns a pointer to the m_ReferenceTetrahedronInfos private
  member. If the priv member is NULL, then computes the volume and matrix inverse.
 */
const AtlasMeshCollection::CellDataContainerType*
AtlasMeshCollection
::GetReferenceTetrahedronInfos() const
{
  if ( !m_ReferenceTetrahedronInfos )
    {
    // Calculate the tetrahedron volume parameters
    //std::cout << "Calculating the tetrahedron volume parameters...";
    m_ReferenceTetrahedronInfos = CellDataContainerType::New();
    for ( AtlasMesh::CellsContainer::Iterator cellIt = m_Cells->Begin();
          cellIt != m_Cells->End();
          ++cellIt )
      {
      AtlasMesh::CellType*  cell = cellIt.Value();
    
      if( cell->GetType() == AtlasMesh::CellType::TETRAHEDRON_CELL )
        {
        // Create info structure and fill in all the fields one by one
        ReferenceTetrahedronInfo  info;

        // Retrieve the reference positions of the vertices
        AtlasMesh::CellType::PointIdIterator  pit = cell->PointIdsBegin();
        const double x0 = m_ReferencePosition->ElementAt( *pit )[ 0 ];
        const double y0 = m_ReferencePosition->ElementAt( *pit )[ 1 ];
        const double z0 = m_ReferencePosition->ElementAt( *pit )[ 2 ];
        ++pit;
        const double x1 = m_ReferencePosition->ElementAt( *pit )[ 0 ];
        const double y1 = m_ReferencePosition->ElementAt( *pit )[ 1 ];
        const double z1 = m_ReferencePosition->ElementAt( *pit )[ 2 ];
        ++pit;
        const double x2 = m_ReferencePosition->ElementAt( *pit )[ 0 ];
        const double y2 = m_ReferencePosition->ElementAt( *pit )[ 1 ];
        const double z2 = m_ReferencePosition->ElementAt( *pit )[ 2 ];
        ++pit;
        const double x3 = m_ReferencePosition->ElementAt( *pit )[ 0 ];
        const double y3 = m_ReferencePosition->ElementAt( *pit )[ 1 ];
        const double z3 = m_ReferencePosition->ElementAt( *pit )[ 2 ];


        // Calculate the volume of the tetrahedron in reference position. Lambda is the Jacobian of
        // the transform from a standarizedized tetrahedron, which has volume 1/6, to the tethrahedron
        // in reference position
        const double  lambda11 = -x0 + x1;
        const double  lambda21 = -y0 + y1;
        const double  lambda31 = -z0 + z1;
        const double  lambda12 = -x0 + x2;
        const double  lambda22 = -y0 + y2;
        const double  lambda32 = -z0 + z2;
        const double  lambda13 = -x0 + x3;
        const double  lambda23 = -y0 + y3;
        const double  lambda33 = -z0 + z3;
        const double referenceVolume = ( lambda11 * ( lambda22*lambda33 - lambda32*lambda23 )
                                      - lambda12 * ( lambda21*lambda33 - lambda31*lambda23 )
                                      + lambda13 * ( lambda21*lambda32 - lambda31*lambda22 ) ) / 6;

        info.m_ReferenceVolumeTimesK = m_K * referenceVolume;

        // Let's precalculate inv( [ p0 p1 p2 p3; 1 1 1 1 ] ) and call it Z
        vnl_matrix_fixed< double, 4, 4 >  referenceMatrix;
        referenceMatrix.put( 0, 0, x0 );
        referenceMatrix.put( 1, 0, y0 );
        referenceMatrix.put( 2, 0, z0 );
        referenceMatrix.put( 3, 0, 1.0f );

        referenceMatrix.put( 0, 1, x1 );
        referenceMatrix.put( 1, 1, y1 );
        referenceMatrix.put( 2, 1, z1 );
        referenceMatrix.put( 3, 1, 1.0f );

        referenceMatrix.put( 0, 2, x2 );
        referenceMatrix.put( 1, 2, y2 );
        referenceMatrix.put( 2, 2, z2 );
        referenceMatrix.put( 3, 2, 1.0f );

        referenceMatrix.put( 0, 3, x3 );
        referenceMatrix.put( 1, 3, y3 );
        referenceMatrix.put( 2, 3, z3 );
        referenceMatrix.put( 3, 3, 1.0f );

	// DNG: might be faster to have a dedicated 4x4 inverse, if not there already
        vnl_matrix_fixed< double, 4, 4 >  inverseReferenceMatrix = vnl_inverse( referenceMatrix );
        info.m_Z11 = inverseReferenceMatrix.get( 0, 0 );
        info.m_Z21 = inverseReferenceMatrix.get( 1, 0 );
        info.m_Z31 = inverseReferenceMatrix.get( 2, 0 );
        info.m_Z41 = inverseReferenceMatrix.get( 3, 0 );

        info.m_Z12 = inverseReferenceMatrix.get( 0, 1 );
        info.m_Z22 = inverseReferenceMatrix.get( 1, 1 );
        info.m_Z32 = inverseReferenceMatrix.get( 2, 1 );
        info.m_Z42 = inverseReferenceMatrix.get( 3, 1 );

        info.m_Z13 = inverseReferenceMatrix.get( 0, 2 );
        info.m_Z23 = inverseReferenceMatrix.get( 1, 2 );
        info.m_Z33 = inverseReferenceMatrix.get( 2, 2 );
        info.m_Z43 = inverseReferenceMatrix.get( 3, 2 );
  
	if(0){//if(cellIt.Index() == 1652908){
         std::cout << "Calculated reference tetrahedron info as follows:" << std::endl;
         std::cout << "     p0: [" << x0 << ", " << y0 << ", " << z0 << "]" << std::endl;
         std::cout << "     p1: [" << x1 << ", " << y1 << ", " << z1 << "]" << std::endl;
         std::cout << "     p2: [" << x2 << ", " << y2 << ", " << z2 << "]" << std::endl;
         std::cout << "     p3: [" << x3 << ", " << y3 << ", " << z3 << "]" << std::endl;
         std::cout << "      first column of Z: [" << info.m_Z11 << ", "
                                                   << info.m_Z21 << ", "
                                                   << info.m_Z31 << ", "
                                                   << info.m_Z41 << "]'" << std::endl;
         std::cout << "     second column of Z: [" << info.m_Z12 << ", "
                                                   << info.m_Z22 << ", "
                                                   << info.m_Z32 << ", "
                                                   << info.m_Z42 << "]'" << std::endl;
         std::cout << "      third column of Z: [" << info.m_Z13 << ", "
                                                   << info.m_Z23 << ", "
                                                   << info.m_Z33 << ", "
                                                   << info.m_Z43 << "]'" << std::endl;
        std::cout << "      m_ReferenceVolumeTimesK: " << info.m_ReferenceVolumeTimesK << std::endl;
	}
        m_ReferenceTetrahedronInfos->InsertElement( cellIt.Index(), info );
        }
      
      } // End loop over all cells

    //std::cout << "...done!" << std::endl;
    }

  return m_ReferenceTetrahedronInfos;

}




//
//
// 
bool
AtlasMeshCollection
::Write( const char* fileName ) const
{

  // Only write if all fields are set
  if ( ( !m_PointParameters ) || ( !m_Cells ) || ( !m_ReferencePosition ) ||
       ( !m_Positions.size() ) )
    {
    std::cerr << "Not a complete mesh collection" << std::endl;
    return false;
    }
    
  // Open the file name
  std::ostringstream  out;

  // Write some general mesh info
  out << "Number of points: " << m_PointParameters->Size() << std::endl;
  out << "Number of cells: " << m_Cells->Size() << std::endl;
  out << "Number of labels: " << m_PointParameters->Begin().Value().m_Alphas.size() << std::endl;
  out << "Number of meshes: " << this->GetNumberOfMeshes() << std::endl;

  // Write out reference position
  out << "Reference position " << std::endl;
  for ( PointsContainerType::ConstIterator  pointIt = m_ReferencePosition->Begin();
        pointIt != m_ReferencePosition->End();
        ++pointIt )
    {
    out << "   " << pointIt.Index() << "  "
        << pointIt.Value()[ 0 ] << "  " << pointIt.Value()[ 1 ] << "  " << pointIt.Value()[ 2 ] << std::endl;
    }
  
  // Write out K
  out << "K: " << m_K << std::endl;
  
    
  // Write out positions
  for ( unsigned int positionNumber = 0; positionNumber < m_Positions.size(); positionNumber++ )
    {
    out << "Position " << positionNumber << std::endl;
    
    PointsContainerType::Pointer  position = m_Positions[ positionNumber ];
    
    PointsContainerType::ConstIterator  pointIt = position->Begin();
    while ( pointIt != position->End() )
      {
      out << "   " << pointIt.Index() << "  " 
          << pointIt.Value()[ 0 ] << "  " << pointIt.Value()[ 1 ] << "  " << pointIt.Value()[ 2 ] << std::endl;
      
      ++pointIt;
      }
    
    }
  
  // Write out cells
  out << "Cells: " << std::endl;
  CellsContainerType::ConstIterator  cellIt = m_Cells->Begin();
  CellsContainerType::ConstIterator  cellEnd = m_Cells->End();
  while ( cellIt != cellEnd )
    {
    AtlasMesh::CellType*  cell = cellIt.Value();
    
    out << "   " << cellIt.Index() << "   ";
    
    if ( cell->GetType() == AtlasMesh::CellType::VERTEX_CELL )
      {
      out << "VERTEX   ";
      }
    else if ( cell->GetType() == AtlasMesh::CellType::LINE_CELL )
      {
      out << "LINE   ";
      }
    else if ( cell->GetType() == AtlasMesh::CellType::TRIANGLE_CELL )
      {
      out << "TRIANGLE   ";
      }
    else if ( cell->GetType() == AtlasMesh::CellType::TETRAHEDRON_CELL )
      {
      out << "TETRAHEDRON   ";
      }
    else
      {
      itkExceptionMacro( "Mesh collection may only contain vertices, lines, triangles, and tetrahedra." );
      }
        
    AtlasMesh::CellType::PointIdIterator  pit = cell->PointIdsBegin();
    while ( pit != cell->PointIdsEnd() )
      {
      out << *pit << " ";
      ++pit;
      }
    out << std::endl;
    
    ++cellIt;
    }
  
    
  // Write out point parameters
  out << "Point parameters: " << std::endl;
  PointDataContainerType::ConstIterator  pointParamIt = m_PointParameters->Begin();
  while ( pointParamIt !=  m_PointParameters->End() )
    {
    out << "   " << pointParamIt.Index() << "   ";
    
    // Alphas
    for ( unsigned int i=0; i < pointParamIt.Value().m_Alphas.size(); i++ )
      {
      out << pointParamIt.Value().m_Alphas[ i ] << "  ";
      }
    
    
    // Can-change alphas
    if ( pointParamIt.Value().m_CanChangeAlphas )
      {
      out << "true  ";
      }
    else
      {
      out << "false  ";
      }
      
    // Can-move X
    if ( pointParamIt.Value().m_CanMoveX )
      {
      out << "true  ";
      }
    else
      {
      out << "false  ";
      }
      
    // Can-move Y
    if ( pointParamIt.Value().m_CanMoveY )
      {
      out << "true  ";
      }
    else
      {
      out << "false  ";
      }
    
    // Can-move Z
    if ( pointParamIt.Value().m_CanMoveZ )
      {
      out << "true  ";
      }
    else
      {
      out << "false  ";
      }
    
    out << std::endl;
    ++pointParamIt;
    }
        
  const std::string  zippedFileName = std::string( fileName ) + ".gz";
  gzFile  file = gzopen( zippedFileName.c_str(), "wb" );
  if ( !file )
    {
    std::cerr << "Can't open " << zippedFileName << " for writing." << std::endl;
    return false;
    }
  const std::string  contents = out.str();
  const bool  written = gzwrite( file, contents.data(), contents.size() ) == static_cast< int >( contents.size() );
  gzclose( file );

  return written;
    
}


//
//
//
template< class T >
static bool GetValue( const std::string line, const std::string& searchString, T& value )
{
  std::size_t  foundPosition;
  std::string  valueString = line;
  
  if ( ( foundPosition = valueString.find( searchString ) ) == std::string::npos )
    return false;
    
  valueString.erase( foundPosition, searchString.size() ); 
  std::istringstream  valueStream( valueString );
  valueStream >> value;

  return true;
}


//  
//
//
bool
AtlasMeshCollection
::Read( const char* fileName )
{
  // Clean up cache of what we may have already
  m_ReferenceTetrahedronInfos = 0;
  m_Meshes.clear();

  // gzread also reads uncompressed files
  gzFile  file = gzopen( fileName, "rb" );
  if ( !file )
    {
    // Try the gz extenstion
    const std::string  zippedFileName = std::string( fileName ) + ".gz";
    file = gzopen( zippedFileName.c_str(), "rb" );
    if ( !file )
      {
      std::cerr << "Can't open " << fileName << " for reading" << std::endl;
      return false;
      }
    }

  std::string  contents;
  char  chunk[ 1 << 16 ];
  int  numberOfBytesRead;
  while ( ( numberOfBytesRead = gzread( file, chunk, sizeof( chunk ) ) ) > 0 )
    {
    contents.append( chunk, numberOfBytesRead );
    }
  gzclose( file );
  if ( numberOfBytesRead < 0 )
    {
    std::cerr << "Can't read " << fileName << std::endl;
    return false;
    }
  std::istringstream  in( contents );

  const int size = 1023;
  char buffer[ size ];
  std::string  line;
  
  // Number of points
  if ( !in.getline( buffer, size ) )
    return false;
  line = buffer;
  unsigned int  numberOfPoints;
  if ( !GetValue( line, "Number of points:",  numberOfPoints ) )
    return false;

  // Number of cells
  if ( !in.getline( buffer, size ) )
    return false;
  line = buffer;
  unsigned int  numberOfCells;
  if ( !GetValue( line, "Number of cells:",  numberOfCells ) )
    return false;
  
  // Number of labels
  if ( !in.getline( buffer, size ) )
    return false;
  line = buffer;
  unsigned int  numberOfLabels;
  if ( !GetValue( line, "Number of labels:",  numberOfLabels ) )
    return false;

  // Number of meshes
  if ( !in.getline( buffer, size ) )
    return false;
  line = buffer;
  unsigned int  numberOfMeshes;
  if ( !GetValue( line, "Number of meshes:",  numberOfMeshes ) )
    return false;
  
  // Some output
  //std::cout << "numberOfPoints: " << numberOfPoints << std::endl;
  //std::cout << "numberOfCells: " << numberOfCells << std::endl;
  //std::cout << "numberOfLabels: " << numberOfLabels << std::endl;
  //std::cout << "numberOfMeshes: " << numberOfMeshes << std::endl;


  // Read reference position
  //std::cout << "Reading reference position " << std::endl;
  
  // Skip the line saying "Reference position"
  if ( !in.getline( buffer, size ) )
    return false;
  
  std::map< AtlasMesh::PointIdentifier, AtlasMesh::PointIdentifier >  pointIdCompressionLookupTable;
  
  m_ReferencePosition = PointsContainerType::New();
  for ( unsigned int pointNumber = 0; pointNumber < numberOfPoints; pointNumber++ )
    {
    // Get the line
    if ( !in.getline( buffer, size ) )
      return false;
    line = buffer;
    std::istringstream  lineStream( line );
    AtlasMesh::PointType  point;
    AtlasMesh::PointIdentifier  id;
    lineStream >> id >> point[ 0 ] >> point[ 1 ] >> point[ 2 ];

    const AtlasMesh::PointIdentifier  originalId = id;
    id = pointIdCompressionLookupTable.size();
    pointIdCompressionLookupTable[ originalId ] = id;

    // On Mac, istringstream cannot convert strings holding tiny float values into floats
    if ( lineStream.fail() )
      {
      itkExceptionMacro( "The following line could not be parsed into floats: " << line );
      }
    
    //std::cout << "   Adding point " << id << ": " << point << std::endl;
    m_ReferencePosition->InsertElement( id, point );
    }
  

  // Read K
  if ( !in.getline( buffer, size ) )
    return false;
  line = buffer;
  if ( !GetValue( line, "K:",  m_K ) )
    return false;
   
  
  // Read positions
  m_Positions.clear();
  for ( unsigned int i = 0; i < numberOfMeshes; i++ )
    {
    //std::cout << "Reading positions " << i << std::endl;
    
    // Skip the line saying "Position X"
    if ( !in.getline( buffer, size ) )
      return false;
    
    PointsContainerType::Pointer  position = PointsContainerType::New();
    for ( unsigned int pointNumber = 0; pointNumber < numberOfPoints; pointNumber++ )
      {
      // Get the line
      if ( !in.getline( buffer, size ) )
        return false;
      line = buffer;
      std::istringstream  lineStream( line );
      AtlasMesh::PointType  point;
      AtlasMesh::PointIdentifier  id;
      lineStream >> id >> point[ 0 ] >> point[ 1 ] >> point[ 2 ];
      
      id = pointIdCompressionLookupTable.find( id )->second;
    
      // On Mac, istringstream cannot convert strings holding tiny float values into floats
      if ( lineStream.fail() )
        {
        itkExceptionMacro( "The following line could not be parsed into floats: " << line );
        }

      //std::cout << "   Adding point " << id << ": " << point << std::endl;
      position->InsertElement( id, point );
      }
      
      
    // Push back
    m_Positions.push_back( position );
    }                                                
   
  
  // Read the cells
  
  // Skip the line saying "Cells:"
  if ( !in.getline( buffer, size ) )
    return false;

  typedef itk::VertexCell< AtlasMesh::CellType >    VertexCell;
  typedef itk::LineCell< AtlasMesh::CellType >      LineCell;
  typedef itk::TriangleCell< AtlasMesh::CellType >  TriangleCell;
  typedef itk::TetrahedronCell< AtlasMesh::CellType >  TetrahedronCell;
  
  std::map< AtlasMesh::CellIdentifier, AtlasMesh::CellIdentifier >  cellIdCompressionLookupTable; 
  
  m_Cells = CellsContainerType::New();
  for ( unsigned int cellNumber = 0; cellNumber < numberOfCells; cellNumber++ )
    {
    // Get the line
    if ( !in.getline( buffer, size ) )
      return false;
    line = buffer;
    std::istringstream  lineStream( line );
    AtlasMesh::CellIdentifier  cellId;
    std::string  cellType;
    lineStream >> cellId >> cellType;
    
    const AtlasMesh::CellIdentifier  originalCellId = cellId;
    cellId = cellIdCompressionLookupTable.size();
    cellIdCompressionLookupTable[ originalCellId ] = cellId;
  
    //std::cout << "Detected cell with id: " << cellId << " of type: " << cellType << std::endl;     
    
    if ( cellType == "VERTEX" )
      {
      // Read the id of the point
      AtlasMesh::PointIdentifier  pointId0;
      lineStream >> pointId0;
    
      pointId0 = pointIdCompressionLookupTable.find( pointId0 )->second;
      
      // Create a new vertex cell
      AtlasMesh::CellAutoPointer newCell;
      newCell.TakeOwnership( new VertexCell );
      newCell->SetPointId( 0, pointId0 );
      
      // Add the cell
      m_Cells->InsertElement( cellId, newCell.ReleaseOwnership() );
      }
    else if ( cellType == "LINE" )
      {
      // Read the id of the points
      AtlasMesh::PointIdentifier  pointId0;
      AtlasMesh::PointIdentifier  pointId1;
      lineStream >> pointId0 >> pointId1;

      pointId0 = pointIdCompressionLookupTable.find( pointId0 )->second;
      pointId1 = pointIdCompressionLookupTable.find( pointId1 )->second;
    
      // Create a new line cell
      AtlasMesh::CellAutoPointer newCell;
      newCell.TakeOwnership( new LineCell );
      newCell->SetPointId( 0, pointId0 );
      newCell->SetPointId( 1, pointId1 );
      
      // Add the cell
      m_Cells->InsertElement( cellId, newCell.ReleaseOwnership() );
      
      }
    else if ( cellType == "TRIANGLE" )
      {
      // Read the id of the points
      AtlasMesh::PointIdentifier  pointId0;
      AtlasMesh::PointIdentifier  pointId1;
      AtlasMesh::PointIdentifier  pointId2;
      lineStream >> pointId0 >> pointId1 >> pointId2;
      
      pointId0 = pointIdCompressionLookupTable.find( pointId0 )->second;
      pointId1 = pointIdCompressionLookupTable.find( pointId1 )->second;
      pointId2 = pointIdCompressionLookupTable.find( pointId2 )->second;
    
      // Create a new triangle cell
      AtlasMesh::CellAutoPointer newCell;
      newCell.TakeOwnership( new TriangleCell );
      newCell->SetPointId( 0, pointId0 );
      newCell->SetPointId( 1, pointId1 );
      newCell->SetPointId( 2, pointId2 );
      
      // Add the cell
      m_Cells->InsertElement( cellId, newCell.ReleaseOwnership() );

      }
    else
      {
      // Read the id of the points
      AtlasMesh::PointIdentifier  pointId0;
      AtlasMesh::PointIdentifier  pointId1;
      AtlasMesh::PointIdentifier  pointId2;
      AtlasMesh::PointIdentifier  pointId3;
      lineStream >> pointId0 >> pointId1 >> pointId2 >> pointId3;
      
      pointId0 = pointIdCompressionLookupTable.find( pointId0 )->second;
      pointId1 = pointIdCompressionLookupTable.find( pointId1 )->second;
      pointId2 = pointIdCompressionLookupTable.find( pointId2 )->second;
      pointId3 = pointIdCompressionLookupTable.find( pointId3 )->second;
    
      // Create a new triangle cell
      AtlasMesh::CellAutoPointer newCell;
      newCell.TakeOwnership( new TetrahedronCell );
      newCell->SetPointId( 0, pointId0 );
      newCell->SetPointId( 1, pointId1 );
      newCell->SetPointId( 2, pointId2 );
      newCell->SetPointId( 3, pointId3 );
      
      // Add the cell
      m_Cells->InsertElement( cellId, newCell.ReleaseOwnership() );

      }
    
    }
    
    
      
  // Read point parameters
  
  // Skip the line saying "Point parameters:"
  if ( !in.getline( buffer, size ) )
    return false;
  
  m_PointParameters = PointDataContainerType::New();
  for ( unsigned int pointNumber = 0; pointNumber < numberOfPoints; pointNumber++ )
    {
     // Get the line
    if ( !in.getline( buffer, size ) )
      return false;
    line = buffer;
    std::istringstream  lineStream( line );
    AtlasMesh::PointIdentifier  pointId;
    lineStream >> pointId;
    pointId = pointIdCompressionLookupTable.find( pointId )->second;
    AtlasAlphasType   alphas( numberOfLabels );
    AtlasMesh::PixelType  pointParameter;
    pointParameter.m_Alphas = alphas;
    for ( unsigned int labelNumber=0; labelNumber < numberOfLabels; labelNumber++ )
      {
      lineStream >> pointParameter.m_Alphas[ labelNumber ];

        // On Mac, istringstream cannot convert strings holding tiny float values into float
        if ( lineStream.fail() )
        {
          pointParameter.m_Alphas[ labelNumber ] = 0.0f;
          lineStream.clear();
        }

      }
    std::string  canChangeAlphasString;
    std::string  canMoveXString;
    std::string  canMoveYString;
    std::string  canMoveZString;
    lineStream >> canChangeAlphasString >> canMoveXString >> canMoveYString >> canMoveZString;
    if ( canChangeAlphasString == "true" )
      {
      pointParameter.m_CanChangeAlphas = true;
      }
    else
      {
      pointParameter.m_CanChangeAlphas = false;
      }
    if ( canMoveXString == "true" )
      {
      pointParameter.m_CanMoveX = true;
      }
    else
      {
      pointParameter.m_CanMoveX = false;
      }
    if ( canMoveYString == "true" )
      {
      pointParameter.m_CanMoveY = true;
      }
    else
      {
      pointParameter.m_CanMoveY = false;
      }
    if ( canMoveZString == "true" )
      {
      pointParameter.m_CanMoveZ = true;
      }
    else
      {
      pointParameter.m_CanMoveZ = false;
      }
   
    // Insert 
    m_PointParameters->InsertElement( pointId, pointParameter );
    }
        

  return true;
}

/*!
  \fn void AtlasMeshCollection::Transform( int meshNumber, const TransformType* transform )
  \brief Applies the given transform to the given mesh. The reference mesh is used when
  meshNumber = nMeshes+1. m_ReferenceTetrahedronInfos and m_Meshes are cleared forcing
  a regeneration of those data.
*/
void
AtlasMeshCollection
::Transform( int meshNumber, const TransformType* transform )
{
  // Sanity check on requested mesh
  if ( meshNumber >= static_cast< int >( m_Positions.size() ) )
    {
    itkExceptionMacro( "Can't transform mesh number " << meshNumber << " because there are only " << m_Positions.size() << " meshes!" );
    }

  if ( !transform )
    {
    std::cout << "No transform set to transform the mesh with!" << std::endl;
    return;
    }

  // Select the position container to work on
  PointsContainerType::Pointer  position;
  if ( meshNumber >= 0 )
    {
    position = m_Positions[ meshNumber ];
    }
  else
    {
    position = m_ReferencePosition;
    }

  // Now loop over all points, and alter their positions
  std::cout << "Transforming points" << std::endl;
  for ( PointsContainerType::Iterator  pointIt = position->Begin();
        pointIt != position->End();
        ++pointIt )
    {
    pointIt.Value() = transform->TransformPoint( pointIt.Value() );
    }


  // Cached data members are no longer valid
  m_ReferenceTetrahedronInfos = 0;
  m_Meshes.clear();

}




} // end namespace kvl
