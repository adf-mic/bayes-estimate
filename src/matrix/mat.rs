use na::storage::{Storage, StorageMut};
use na::{
    allocator::Allocator, DefaultAllocator, Dim, Matrix, MatrixN, MatrixMN, RealField, Scalar, SquareMatrix,
    Vector,
};
use nalgebra as na;
use na::constraint::{DimEq, ShapeConstraint};
use na::{SliceStorage, SliceStorageMut, U1, MatrixSlice};
use na::storage::{RStride, CStride};

pub type MatrixUDU<N, D> = MatrixN<N, D>;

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

pub fn disjoint_columns<N: RealField, R: Dim, C: Dim>(m: &mut MatrixMN<N, R, C>, col1: usize, col2: usize) ->
    (Matrix<N, R, U1, SliceStorageMut<N, R, U1, U1, U1>>, MatrixSlice<N, R, U1, RStride<N, R, C>, CStride<N, R, C>>)
    where DefaultAllocator: Allocator<N, R, C>
{
    assert!(col1 != col2, "columns not disjoint");
    let col_shape = (m.data.shape().0, U1);

    unsafe {
        let col_start_ptr = m.data.ptr_mut().offset((col1 * m.nrows()) as isize);
        let data1 = SliceStorageMut::<N,_,U1,_,_>::from_raw_parts(col_start_ptr, col_shape, (U1, U1));
        let col_slice1= Matrix::<N,R,U1,_>::from_data_statically_unchecked(data1);
        let data2 = SliceStorage::new_unchecked(&m.data, (0, col2), col_shape);
        let col_slice2= Matrix::<N,R,U1,_>::from_data_statically_unchecked(data2);
        (col_slice1, col_slice2)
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

