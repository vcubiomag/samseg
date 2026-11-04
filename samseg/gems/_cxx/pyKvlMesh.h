#ifndef GEMS_PYKVLMESH_H_H
#define GEMS_PYKVLMESH_H_H

#include <string>
#include <vector>
#include "itkObject.h"
#include "kvlAtlasMeshCollection.h"
#include "pyKvlNumpy.h"
#include "pyKvlTransform.h"

typedef kvl::AtlasMeshCollection::Pointer MeshCollectionPointer;
typedef kvl::AtlasMesh::ConstPointer MeshPointer;
typedef kvl::AtlasMesh::PointsContainer* PointSetPointer;
typedef kvl::AtlasMesh::PointsContainer::ConstPointer PointSetConstPointer;
typedef kvl::AtlasMesh::PointDataContainer* PointDataPointer;
typedef kvl::AtlasMesh::PointDataContainer::ConstPointer PointDataConstPointer;
typedef std::vector<double> SCALE_3D;

class KvlMesh {

public:
    // Python accessible
    NumpyArray<double> GetPointSet() const;
    void SetPointSet(const Matrix &source);
    NumpyArray<double> GetAlphas() const;
    void SetAlphas(const nb::object &source);
    void Scale(const SCALE_3D &scaling);
    NumpyArray<uint16_t> RasterizeMesh(const std::vector<size_t> &size, int classNumber=-1);
    NumpyArray<double> RasterizeValues(std::vector<size_t> size, const nb::ndarray<const double, nb::c_contig> &values);
    KvlMesh* GetSubmesh( const nb::ndarray<bool, nb::ndim<1>> &mask );

    // C++ Only
    KvlMesh(MeshPointer& aMesh);
    const char *GetNameOfClass() const {
        return "KvlMesh";
    }
    MeshPointer mesh;
};

class KvlMeshCollection {
    MeshCollectionPointer  meshCollection;
public:
    // Python accessible
    KvlMeshCollection();
    void Read(const std::string &meshCollectionFileName);
    void Write(const std::string &meshCollectionFileName);
    double GetK() const;
    void SetK(double k);
    KvlMesh* GetReferenceMesh();
    void Transform(const KvlTransform &transform);

    // C++ use only
    const char *GetNameOfClass() const {
        return "KvlMeshCollection";
    }
};

NumpyArray<double> PointSetToNumpy(PointSetConstPointer points);
void CopyNumpyToPointSet(PointSetPointer points, const Matrix &source);
NumpyArray<double> AlphasToNumpy(PointDataConstPointer alphas);
void CopyNumpyToPointDataSet(PointDataPointer alphas, const Matrix &source);
void CreatePointSetFromNumpy(PointSetPointer targetPoints, const Matrix &source);

#endif //GEMS_PYKVLMESH_H_H
