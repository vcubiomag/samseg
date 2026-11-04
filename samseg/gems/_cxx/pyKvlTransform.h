#ifndef GEMS_PYKVLTRANSFORM_H
#define GEMS_PYKVLTRANSFORM_H

#include "itkAffineTransform.h"
#include "pyKvlNumpy.h"

typedef itk::AffineTransform< double, 3 > TransformType;
typedef TransformType::Pointer TransformPointer;

class KvlTransform {
public:
    // Python accessible
    KvlTransform(const nb::ndarray<const double, nb::shape<4, 4>, nb::f_contig> &transformMatrix);
    NumpyArray<double> AsNumpyArray() const;

    // C++ use only
    TransformPointer m_transform;

    KvlTransform(TransformPointer transform) : m_transform(transform) {};
    const TransformPointer GetTransform() const {
        return m_transform;
    }

};
#endif //GEMS_PYKVLTRANSFORM_H
