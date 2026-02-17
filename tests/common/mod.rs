pub mod fat_estimators;
pub mod rtheta;
pub mod simple;

use nalgebra::allocator::Allocator;
use nalgebra::storage::Storage;
use nalgebra::{DefaultAllocator, Dim, Matrix, OMatrix, RealField};

pub fn new_copy<N: RealField, R: Dim, C: Dim, R1: Dim, C1: Dim, S1: Storage<N, R1, C1>>(
    r: R,
    c: C,
    m: Matrix<N, R1, C1, S1>,
) -> OMatrix<N, R, C>
where
    DefaultAllocator: Allocator<R, C>,
{
    OMatrix::<N, R, C>::from_iterator_generic(r, c, m.view_range(0..r.value(), 0..c.value()).iter().cloned())
}
