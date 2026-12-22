#ifndef __kvlAtlasMeshQuantizedMultiAlphaDrawer_h
#define __kvlAtlasMeshQuantizedMultiAlphaDrawer_h

#include "kvlAtlasMeshRasterizor.h"
#include "itkImage.h"


namespace kvl
{


/**
 *
 * Draws the alphas of all classes at once, as probabilities scaled to the range of an 
 * unsigned short, into a buffer provided by the user. The buffer holds one image per 
 * class, one after the other. 
 * 
 * Unlike AtlasMeshMultiAlphaDrawer this needs no memory beyond the buffer itself, which
 * matters when there are many classes.
 * 
 */
class AtlasMeshQuantizedMultiAlphaDrawer: public AtlasMeshRasterizor
{
public :
  
  /** Standard class typedefs */
  typedef AtlasMeshQuantizedMultiAlphaDrawer  Self;
  typedef AtlasMeshRasterizor Superclass;
  typedef itk::SmartPointer< Self >  Pointer;
  typedef itk::SmartPointer< const Self >  ConstPointer;

  /** Method for creation through the object factory. */
  itkNewMacro( Self );

  /** Run-time type information (and related methods). */
  itkTypeMacro( AtlasMeshQuantizedMultiAlphaDrawer, itk::Object );

  /** Some typedefs */
  typedef itk::Image< unsigned short, 3 >  ImageType;

  /** The buffer needs to have room for as many images of the size of the region as the mesh
      has classes. Only the voxels inside the mesh are written to. */
  void SetBuffer( ImageType::PixelType* buffer, const ImageType::RegionType&  region )
    {
    m_Image = ImageType::New();
    m_Image->SetRegions( region );
    m_Image->GetPixelContainer()->SetImportPointer( buffer, region.GetNumberOfPixels(), false );
    }

  
protected:
  AtlasMeshQuantizedMultiAlphaDrawer();
  virtual ~AtlasMeshQuantizedMultiAlphaDrawer();
  
  //
  bool RasterizeTetrahedron( const AtlasMesh* mesh, 
                             AtlasMesh::CellIdentifier tetrahedronId,
                             int threadNumber );

private:
  AtlasMeshQuantizedMultiAlphaDrawer(const Self&); //purposely not implemented
  void operator=(const Self&); //purposely not implemented
  
  // The image of the first class
  ImageType::Pointer  m_Image;
  
};


} // end namespace kvl

#endif
