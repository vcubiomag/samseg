#include "kvlAtlasMeshCollection.h"

#include <algorithm>
#include <charconv>
#include <cmath>
#include <filesystem>
#include <limits>
#include <list>
#include <memory>
#include <mutex>
#include <string>
#include <string_view>
#include <type_traits>

#include "itk_zlib.h"
#include "itkTetrahedronCell.h"

namespace kvl
{

namespace
{

constexpr std::uint32_t  unknownId = std::numeric_limits< std::uint32_t >::max();

// Reads the whitespace-separated tokens of an atlas file
class TokenReader
{
public:
  explicit TokenReader( std::string_view text ) : m_Text( text ) {}

  std::string_view NextToken()
  {
    const std::size_t  begin = m_Text.find_first_not_of( " \t\r\n" );
    if ( begin == std::string_view::npos )
      {
      itkGenericExceptionMacro( "Unexpected end of mesh collection file" );
      }
    m_Text.remove_prefix( begin );
    const std::size_t  end = std::min( m_Text.find_first_of( " \t\r\n" ), m_Text.size() );
    const std::string_view  token = m_Text.substr( 0, end );
    m_Text.remove_prefix( end );
    return token;
  }

  template< typename T >
  T Next()
  {
    const std::string_view  token = this->NextToken();
    T  value{};
    const auto  [ end, error ] = std::from_chars( token.data(), token.data() + token.size(), value );
    if constexpr ( std::is_floating_point_v< T > )
      {
      // Values too tiny to represent are zero for our purposes
      if ( error == std::errc::result_out_of_range )
        {
        return T( 0 );
        }
      }
    if ( error != std::errc() )
      {
      itkGenericExceptionMacro( "Could not parse number from: " << std::string( token ) );
      }
    return value;
  }

  void SkipPast( char character )
  {
    const std::size_t  position = m_Text.find( character );
    if ( position == std::string_view::npos )
      {
      itkGenericExceptionMacro( "Unexpected end of mesh collection file" );
      }
    m_Text.remove_prefix( position + 1 );
  }

  // Skips a line consisting of only text, starting from the end of the previous one
  void SkipTextLine()
  {
    this->NextToken();
    this->SkipPast( '\n' );
  }

private:
  std::string_view  m_Text;
};

bool ReadDecompressed( const char* fileName, std::string& contents )
{
  // gzread also reads uncompressed files
  gzFile  file = gzopen( fileName, "rb" );
  if ( !file )
    {
    return false;
    }

  gzbuffer( file, 1 << 20 );
  constexpr std::size_t  chunkSize = 1 << 24;
  std::size_t  size = 0;
  int  numberOfBytesRead = 0;
  do
    {
    size += numberOfBytesRead;
    contents.resize( size + chunkSize );
    numberOfBytesRead = gzread( file, contents.data() + size, chunkSize );
    }
  while ( numberOfBytesRead > 0 );
  gzclose( file );
  contents.resize( size );
  return numberOfBytesRead == 0;
}

// An atlas file as read from disk. A run reads the same few files many times, for each of which inflating and parsing
// hundreds of megabytes of text is by far the most expensive part.
struct ParsedAtlas
{
  std::vector< AtlasMesh::PointType >  m_ReferencePosition;
  std::vector< std::vector< AtlasMesh::PointType > >  m_Positions;
  std::vector< std::array< std::uint32_t, 4 > >  m_Tetrahedra;
  std::array< std::vector< std::uint32_t >, 3 >  m_LowerDimensionalCells;
  std::vector< float >  m_Alphas;
  std::vector< std::uint8_t >  m_Flags;
  std::size_t  m_NumberOfLabels = 0;
  double  m_K = 0;
};

std::shared_ptr< const ParsedAtlas > ParseAtlas( const std::string& contents )
{
  auto  parsed = std::make_shared< ParsedAtlas >();
  TokenReader  reader( contents );

  const auto  readCount =
    [ & ]()
      {
      reader.SkipPast( ':' );
      return reader.Next< std::uint32_t >();
      };
  const std::uint32_t  numberOfPoints = readCount();
  const std::uint32_t  numberOfCells = readCount();
  const std::uint32_t  numberOfLabels = readCount();
  const std::uint32_t  numberOfMeshes = readCount();
  reader.SkipPast( '\n' );
  parsed->m_NumberOfLabels = numberOfLabels;

  const auto  readPoint =
    [ & ]()
      {
      AtlasMesh::PointType  point;
      for ( int axis = 0; axis < 3; axis++ )
        {
        point[ axis ] = reader.Next< double >();
        }
      return point;
      };

  // Node ids in a file can have gaps, which the rest of the code doesn't allow
  std::vector< std::uint32_t >  compressedIds;
  reader.SkipTextLine();
  parsed->m_ReferencePosition.resize( numberOfPoints );
  for ( std::uint32_t pointNumber = 0; pointNumber < numberOfPoints; pointNumber++ )
    {
    const std::uint32_t  id = reader.Next< std::uint32_t >();
    if ( id >= compressedIds.size() )
      {
      compressedIds.resize( std::max< std::size_t >( id + 1, numberOfPoints ), unknownId );
      }
    compressedIds[ id ] = pointNumber;
    parsed->m_ReferencePosition[ pointNumber ] = readPoint();
    }

  reader.SkipPast( ':' );
  parsed->m_K = reader.Next< double >();
  reader.SkipPast( '\n' );

  parsed->m_Positions.resize( numberOfMeshes );
  for ( auto& points : parsed->m_Positions )
    {
    reader.SkipTextLine();
    points.resize( numberOfPoints );
    for ( std::uint32_t pointNumber = 0; pointNumber < numberOfPoints; pointNumber++ )
      {
      const std::uint32_t  id = compressedIds[ reader.Next< std::uint32_t >() ];
      points[ id ] = readPoint();
      }
    }

  reader.SkipTextLine();
  for ( std::uint32_t cellNumber = 0; cellNumber < numberOfCells; cellNumber++ )
    {
    reader.NextToken();
    const std::string_view  cellType = reader.NextToken();
    const int  numberOfCellPoints = ( cellType == "VERTEX" ) ? 1 : ( cellType == "LINE" ) ? 2 : ( cellType == "TRIANGLE" ) ? 3 : 4;
    if ( numberOfCellPoints < 4 )
      {
      auto&  ids = parsed->m_LowerDimensionalCells[ numberOfCellPoints - 1 ];
      for ( int point = 0; point < numberOfCellPoints; point++ )
        {
        ids.push_back( compressedIds[ reader.Next< std::uint32_t >() ] );
        }
      }
    else
      {
      auto&  ids = parsed->m_Tetrahedra.emplace_back();
      for ( auto& id : ids )
        {
        id = compressedIds[ reader.Next< std::uint32_t >() ];
        }
      }
    }

  reader.SkipTextLine();
  parsed->m_Alphas.resize( std::size_t( numberOfPoints ) * numberOfLabels );
  parsed->m_Flags.resize( numberOfPoints );
  for ( std::uint32_t pointNumber = 0; pointNumber < numberOfPoints; pointNumber++ )
    {
    const std::uint32_t  node = compressedIds[ reader.Next< std::uint32_t >() ];
    float*  alphas = parsed->m_Alphas.data() + std::size_t( node ) * numberOfLabels;
    for ( std::uint32_t labelNumber = 0; labelNumber < numberOfLabels; labelNumber++ )
      {
      // Subnormal alphas are noise, and would only make the atlas less sparse
      const float  alpha = reader.Next< float >();
      alphas[ labelNumber ] = ( std::abs( alpha ) < std::numeric_limits< float >::min() ) ? 0.0f : alpha;
      }
    std::uint8_t  flags = 0;
    for ( int flag = 0; flag < 4; flag++ )
      {
      flags |= static_cast< std::uint8_t >( reader.NextToken() == "true" ) << flag;
      }
    parsed->m_Flags[ node ] = flags;
    }

  return parsed;
}

// Returns null if the file can't be read
std::shared_ptr< const ParsedAtlas > GetParsedAtlas( const char* fileName )
{
  std::error_code  error;
  std::filesystem::path  path( fileName );
  if ( !std::filesystem::exists( path, error ) )
    {
    path += ".gz";
    }
  const auto  modificationTime = std::filesystem::last_write_time( path, error );
  if ( error )
    {
    return nullptr;
    }
  const auto  fileSize = std::filesystem::file_size( path, error );

  struct Entry
  {
    std::filesystem::path  m_Path;
    std::filesystem::file_time_type  m_ModificationTime;
    std::uintmax_t  m_FileSize;
    std::shared_ptr< const ParsedAtlas >  m_Atlas;
  };
  static std::mutex  mutex;
  static std::list< Entry >  cache; // Most recently used first
  constexpr std::size_t  cacheSize = 3;

  const std::lock_guard< std::mutex >  lock( mutex );
  const auto  match = std::find_if( cache.begin(), cache.end(),
    [ & ]( const Entry& entry )
      {
      return entry.m_Path == path && entry.m_ModificationTime == modificationTime && entry.m_FileSize == fileSize;
      } );
  if ( match != cache.end() )
    {
    cache.splice( cache.begin(), cache, match );
    return cache.front().m_Atlas;
    }

  std::string  contents;
  if ( !ReadDecompressed( path.c_str(), contents ) )
    {
    return nullptr;
    }
  auto  atlas = ParseAtlas( contents );
  cache.push_front( { path, modificationTime, fileSize, atlas } );
  if ( cache.size() > cacheSize )
    {
    cache.pop_back();
    }
  return atlas;
}

template< typename TValue >
void AppendNumber( std::string& out, TValue value )
{
  char  buffer[ 32 ];
  std::to_chars_result  result;
  if constexpr ( std::is_floating_point_v< TValue > )
    {
    result = std::to_chars( buffer, buffer + sizeof( buffer ), value, std::chars_format::general, 6 );
    }
  else
    {
    result = std::to_chars( buffer, buffer + sizeof( buffer ), value );
    }
  out.append( buffer, result.ptr );
}

template< typename... TPieces >
void Append( std::string& out, const TPieces&... pieces )
{
  const auto  appendPiece =
    [ &out ]( const auto& piece )
      {
      if constexpr ( std::is_arithmetic_v< std::decay_t< decltype( piece ) > > )
        {
        AppendNumber( out, piece );
        }
      else
        {
        out += piece;
        }
      };
  ( appendPiece( pieces ), ... );
}

void AppendPositions( std::string& out, const AtlasMesh::PointsContainer* position )
{
  const auto&  points = position->CastToSTLConstContainer();
  for ( std::size_t node = 0; node < points.size(); node++ )
    {
    Append( out, "   ", node, "  ", points[ node ][ 0 ], "  ", points[ node ][ 1 ], "  ", points[ node ][ 2 ], "\n" );
    }
}

} // end anonymous namespace

AtlasMeshCollection
::~AtlasMeshCollection()
{
  this->ReleaseCells();
}

void
AtlasMeshCollection
::ReleaseCells()
{
  // A mesh still holding on to the cells deletes them itself when it goes
  if ( m_Cells && m_Cells->GetReferenceCount() == 1 )
    {
    for ( const auto* cell : m_Cells->CastToSTLConstContainer() )
      {
      delete cell;
      }
    }
  m_Cells = nullptr;
}

AtlasMesh::ConstPointer
AtlasMeshCollection
::GetReferenceMesh() const
{
  AtlasMesh::Pointer  mesh = AtlasMesh::New();
  mesh->SetPoints( m_ReferencePosition );
  mesh->SetCells( m_Cells );
  mesh->SetPointData( m_PointParameters );
  mesh->SetCellData( const_cast< CellDataContainerType* >( this->GetReferenceTetrahedronInfos() ) );
  return mesh.GetPointer();
}

const AtlasMeshCollection::CellDataContainerType*
AtlasMeshCollection
::GetReferenceTetrahedronInfos() const
{
  if ( m_ReferenceTetrahedronInfos )
    {
    return m_ReferenceTetrahedronInfos;
    }

  m_ReferenceTetrahedronInfos = CellDataContainerType::New();
  const auto&  cells = m_Cells->CastToSTLConstContainer();
  auto&  infos = m_ReferenceTetrahedronInfos->CastToSTLContainer();
  infos.resize( cells.size() );
  const auto&  positions = m_ReferencePosition->CastToSTLConstContainer();
  for ( std::size_t cellNumber = 0; cellNumber < cells.size(); cellNumber++ )
    {
    const auto*  pointIds = cells[ cellNumber ]->PointIdsBegin();
    const auto&  p0 = positions[ pointIds[ 0 ] ];
    const auto&  p1 = positions[ pointIds[ 1 ] ];
    const auto&  p2 = positions[ pointIds[ 2 ] ];
    const auto&  p3 = positions[ pointIds[ 3 ] ];

    // Lambda is the Jacobian of the transform from a standardized tetrahedron, which has volume 1/6, to the
    // tetrahedron in reference position. Its inverse has what's needed of inv( [ p0 p1 p2 p3; 1 1 1 1 ] ): the
    // last three rows, with the first row making the columns sum to zero.
    const double  a = p1[ 0 ] - p0[ 0 ], b = p2[ 0 ] - p0[ 0 ], c = p3[ 0 ] - p0[ 0 ];
    const double  d = p1[ 1 ] - p0[ 1 ], e = p2[ 1 ] - p0[ 1 ], f = p3[ 1 ] - p0[ 1 ];
    const double  g = p1[ 2 ] - p0[ 2 ], h = p2[ 2 ] - p0[ 2 ], i = p3[ 2 ] - p0[ 2 ];
    const double  A = e * i - f * h, B = f * g - d * i, C = d * h - e * g;
    const double  determinant = a * A + b * B + c * C;
    const double  inverse = 1.0 / determinant;

    ReferenceTetrahedronInfo&  info = infos[ cellNumber ];
    info.m_ReferenceVolumeTimesK = m_K * determinant / 6;
    info.m_Z21 = A * inverse;
    info.m_Z31 = B * inverse;
    info.m_Z41 = C * inverse;
    info.m_Z22 = ( c * h - b * i ) * inverse;
    info.m_Z32 = ( a * i - c * g ) * inverse;
    info.m_Z42 = ( b * g - a * h ) * inverse;
    info.m_Z23 = ( b * f - c * e ) * inverse;
    info.m_Z33 = ( c * d - a * f ) * inverse;
    info.m_Z43 = ( a * e - b * d ) * inverse;
    info.m_Z11 = -( info.m_Z21 + info.m_Z31 + info.m_Z41 );
    info.m_Z12 = -( info.m_Z22 + info.m_Z32 + info.m_Z42 );
    info.m_Z13 = -( info.m_Z23 + info.m_Z33 + info.m_Z43 );
    }

  return m_ReferenceTetrahedronInfos;
}

bool
AtlasMeshCollection
::Write( const char* fileName ) const
{
  if ( !m_PointParameters || !m_Cells || !m_ReferencePosition || m_Positions.empty() )
    {
    std::cerr << "Not a complete mesh collection" << std::endl;
    return false;
    }

  const auto&  parameters = m_PointParameters->CastToSTLConstContainer();
  const auto&  tetrahedra = m_Cells->CastToSTLConstContainer();
  constexpr std::string_view  cellTypes[ 3 ] = { "VERTEX   ", "LINE   ", "TRIANGLE   " };

  std::size_t  numberOfCells = tetrahedra.size();
  for ( std::size_t points = 1; points <= 3; points++ )
    {
    numberOfCells += m_LowerDimensionalCells[ points - 1 ].size() / points;
    }

  std::string  out;
  out.reserve( 256 * ( numberOfCells + parameters.size() ) );
  Append( out, "Number of points: ", parameters.size(), "\n" );
  Append( out, "Number of cells: ", numberOfCells, "\n" );
  Append( out, "Number of labels: ", parameters.front().m_Alphas.size(), "\n" );
  Append( out, "Number of meshes: ", m_Positions.size(), "\n" );

  Append( out, "Reference position \n" );
  AppendPositions( out, m_ReferencePosition );

  Append( out, "K: ", m_K, "\n" );

  for ( std::size_t positionNumber = 0; positionNumber < m_Positions.size(); positionNumber++ )
    {
    Append( out, "Position ", positionNumber, "\n" );
    AppendPositions( out, m_Positions[ positionNumber ] );
    }

  Append( out, "Cells: \n" );
  std::size_t  cellId = 0;
  for ( std::size_t points = 1; points <= 3; points++ )
    {
    const auto&  ids = m_LowerDimensionalCells[ points - 1 ];
    for ( std::size_t i = 0; i < ids.size(); i += points, cellId++ )
      {
      Append( out, "   ", cellId, "   ", cellTypes[ points - 1 ] );
      for ( std::size_t point = 0; point < points; point++ )
        {
        Append( out, ids[ i + point ], " " );
        }
      out += '\n';
      }
    }
  for ( const auto* cell : tetrahedra )
    {
    Append( out, "   ", cellId++, "   TETRAHEDRON   " );
    for ( auto pit = cell->PointIdsBegin(); pit != cell->PointIdsEnd(); ++pit )
      {
      Append( out, *pit, " " );
      }
    out += '\n';
    }

  const auto  flag = []( bool value ) { return value ? std::string_view( "true  " ) : std::string_view( "false  " ); };
  Append( out, "Point parameters: \n" );
  for ( std::size_t node = 0; node < parameters.size(); node++ )
    {
    Append( out, "   ", node, "   " );
    for ( const float alpha : parameters[ node ].m_Alphas )
      {
      Append( out, alpha, "  " );
      }
    Append( out, flag( parameters[ node ].m_CanChangeAlphas ), flag( parameters[ node ].m_CanMoveX ),
            flag( parameters[ node ].m_CanMoveY ), flag( parameters[ node ].m_CanMoveZ ), "\n" );
    }

  // These are intermediate files, read back within the same run, so don't spend time on compressing them hard
  const std::string  zippedFileName = std::string( fileName ) + ".gz";
  gzFile  file = gzopen( zippedFileName.c_str(), "wb1" );
  if ( !file )
    {
    std::cerr << "Can't open " << zippedFileName << " for writing." << std::endl;
    return false;
    }
  gzbuffer( file, 1 << 20 );
  bool  written = true;
  for ( std::size_t offset = 0; offset < out.size() && written; )
    {
    const unsigned int  chunk = static_cast< unsigned int >( std::min< std::size_t >( out.size() - offset, 1u << 30 ) );
    written = gzwrite( file, out.data() + offset, chunk ) == static_cast< int >( chunk );
    offset += chunk;
    }
  gzclose( file );
  return written;
}

bool
AtlasMeshCollection
::Read( const char* fileName )
{
  const auto  parsed = GetParsedAtlas( fileName );
  if ( !parsed )
    {
    std::cerr << "Can't read " << fileName << std::endl;
    return false;
    }

  m_ReferenceTetrahedronInfos = nullptr;
  m_K = parsed->m_K;

  m_ReferencePosition = PointsContainerType::New();
  m_ReferencePosition->CastToSTLContainer() = parsed->m_ReferencePosition;
  m_Positions.clear();
  for ( const auto& positions : parsed->m_Positions )
    {
    auto  position = PointsContainerType::New();
    position->CastToSTLContainer() = positions;
    m_Positions.push_back( position );
    }

  using TetrahedronCell = itk::TetrahedronCell< AtlasMesh::CellType >;
  this->ReleaseCells();
  m_Cells = CellsContainerType::New();
  auto&  cells = m_Cells->CastToSTLContainer();
  cells.reserve( parsed->m_Tetrahedra.size() );
  for ( const auto& ids : parsed->m_Tetrahedra )
    {
    auto*  cell = new TetrahedronCell;
    std::copy( ids.begin(), ids.end(), cell->PointIdsBegin() );
    cells.push_back( cell );
    }
  m_LowerDimensionalCells = parsed->m_LowerDimensionalCells;

  m_PointParameters = PointDataContainerType::New();
  auto&  parameters = m_PointParameters->CastToSTLContainer();
  const std::size_t  numberOfPoints = parsed->m_ReferencePosition.size();
  parameters.resize( numberOfPoints );
  for ( std::size_t node = 0; node < numberOfPoints; node++ )
    {
    PointParameters&  parameter = parameters[ node ];
    parameter.m_Alphas.SetSize( parsed->m_NumberOfLabels );
    std::copy_n( parsed->m_Alphas.data() + node * parsed->m_NumberOfLabels, parsed->m_NumberOfLabels, parameter.m_Alphas.data_block() );
    const std::uint8_t  flags = parsed->m_Flags[ node ];
    parameter.m_CanChangeAlphas = flags & 1;
    parameter.m_CanMoveX = flags & 2;
    parameter.m_CanMoveY = flags & 4;
    parameter.m_CanMoveZ = flags & 8;
    }

  return true;
}

void
AtlasMeshCollection
::Transform( int meshNumber, const TransformType* transform )
{
  if ( meshNumber >= static_cast< int >( m_Positions.size() ) )
    {
    itkExceptionMacro( "Can't transform mesh number " << meshNumber << " because there are only " << m_Positions.size() << " meshes!" );
    }

  const PointsContainerType::Pointer  position = ( meshNumber >= 0 ) ? m_Positions[ meshNumber ] : m_ReferencePosition;
  for ( auto& point : position->CastToSTLContainer() )
    {
    point = transform->TransformPoint( point );
    }

  // Cached data members are no longer valid
  m_ReferenceTetrahedronInfos = nullptr;
}

} // end namespace kvl
