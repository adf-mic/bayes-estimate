#![allow(dead_code)]

use na::{
    allocator::Allocator, DefaultAllocator, Dim, Matrix, MatrixMN, RealField, Scalar, SquareMatrix,
    Vector,
};
use na::{MatrixSliceMut, SliceStorageMut, U1};
use na::constraint::{DimEq, ShapeConstraint};
use na::storage::{Storage, StorageMut};
use nalgebra as na;

/// Computes the quadratic form `self = alpha * lhs * mid * lhs.transpose() + beta * self`.
///
/// 'mid' is a diagonal matrix represented by a Vector.
pub fn quadform_tr<N: RealField, D1, S, R3, C3, S3, D4, S4>(
    mat: &mut SquareMatrix<N, D1, S>,
    alpha: N,
    lhs: &Matrix<N, R3, C3, S3>,
    mid: &Vector<N, D4, S4>,
    beta: N
) where
    D1: Dim,
    S: StorageMut<N, D1, D1>,
    R3: Dim,
    C3: Dim,
    D4: Dim,
    S3: Storage<N, R3, C3>,
    S4: Storage<N, D4>,
    ShapeConstraint: DimEq<D1, R3> + DimEq<C3, D4>,
{
    mat.ger(alpha * mid[0], &lhs.column(0), &lhs.column(0), beta);

    for j in 1..mid.nrows() {
        mat.ger(alpha * mid[j], &lhs.column(j), &lhs.column(j), N::one());
    }
}

/// Computes the quadratic form `self = alpha * lhs * lhs.transpose() + beta * self`.
///
/// there is no 'mid'.
pub fn quadform_tr_x<N: RealField, D1, S, R3, C3, S3>(
    mat: &mut SquareMatrix<N, D1, S>,
    alpha: N,
    lhs: &Matrix<N, R3, C3, S3>,
    beta: N,
) where
    D1: Dim,
    S: StorageMut<N, D1, D1>,
    R3: Dim,
    C3: Dim,
    S3: Storage<N, R3, C3>,
    ShapeConstraint: DimEq<D1, R3>,
{
    mat.ger(alpha, &lhs.column(0), &lhs.column(0), beta);

    for j in 1..lhs.ncols() {
        mat.ger(alpha, &lhs.column(j), &lhs.column(j), N::one());
    }
}

pub fn as_zeros<N: RealField, R: Dim, C: Dim>(shape: (R, C)) -> MatrixMN<N, R, C>
where
    DefaultAllocator: Allocator<N, R, C>,
{
    MatrixMN::zeros_generic(shape.0, shape.1)
}

pub fn copy_from<N, R1, C1, SB1, R2, C2, SB2>(
    this: &mut Matrix<N, R1, C1, SB1>,
    other: &Matrix<N, R2, C2, SB2>,
) where
    N: Scalar + Copy,
    R1: Dim,
    C1: Dim,
    SB1: StorageMut<N, R1, C1>,
    R2: Dim,
    C2: Dim,
    SB2: Storage<N, R2, C2>,
{
    assert!(
        this.shape() == other.shape(),
        "Unable to copy from a matrix with a different shape."
    );

    for j in 0..this.ncols() {
        for i in 0..this.nrows() {
            this[(i, j)] = other[(i, j)];
        }
    }
}

/// Create two mutable column slices to a Matrix.
///
/// This is safe when the columns are disjoint and the Matix has StorageMut, in this case the Matrix elements
/// refered to by the two columns must be disjoint.
pub fn disjoint_columns_mut<N: RealField, R: Dim, C: Dim, S: StorageMut<N, R, C>>(m: &mut Matrix<N, R, C, S>, col1: usize, col2: usize) ->
(Matrix<N, R, U1, SliceStorageMut<N, R, U1, U1, U1>>, MatrixSliceMut<N, R, U1, S::RStride, S::CStride>)
{
    assert!(col1 != col2, "columns not disjoint");
    let col_shape = (m.data.shape().0, U1);

    unsafe {
        let col_start_ptr = m.as_mut_ptr().offset((col1 * m.nrows()) as isize);
        let data1 = SliceStorageMut::from_raw_parts(col_start_ptr, col_shape, (U1, U1));
        let col_slice1 = Matrix::from_data_statically_unchecked(data1);
        (col_slice1, m.column_mut(col2))
    }
}

/// Create two mutable row slices to a Matrix.
///
/// This is safe when the rows are disjoint and the Matix has StorageMut, in this case the Matrix elements
/// refered to by the two rows must be disjoint.
pub fn disjoint_rows_mut<N: RealField, R: Dim, C: Dim, S: StorageMut<N, R, C>>(m: &mut Matrix<N, R, C, S>, row1: usize, row2: usize) ->
(Matrix<N, U1, C, SliceStorageMut<N, U1, C, U1, R>>, MatrixSliceMut<N, U1, C, S::RStride, S::CStride>)
{
    assert!(row1 != row2, "rows not disjoint");
    let row_shape = (U1, m.data.shape().1);

    unsafe {
        let col_start_ptr = m.as_mut_ptr();
        let data1 = SliceStorageMut::from_raw_parts(col_start_ptr, row_shape, (U1, m.data.shape().0));
        let row_slice1 = Matrix::from_data_statically_unchecked(data1);
        (row_slice1, m.row_mut(row2))
    }
}

/// Checks a the reciprocal condition number is > 0 .
///
/// IEC 559 NaN values are never true
pub fn check_positive<'a, N: RealField>(rcond: N, message: &'a str) -> Result<N, &'a str> {
    if rcond > N::zero() {
        Ok(rcond)
    } else {
        Err(message)
    }
}

/// Checks a the reciprocal condition number is >= 0 .
///
/// IEC 559 NaN values are never true
pub fn check_non_negativ<'a, N: RealField>(rcond: N, message: &'a str) -> Result<N, &'a str> {
    if rcond >= N::zero() {
        Ok(rcond)
    } else {
        Err(message)
    }
}

