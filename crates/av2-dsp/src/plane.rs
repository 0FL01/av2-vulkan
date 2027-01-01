//! Sample storage of one color plane.

#[derive(Clone, Debug, Default)]
pub struct Plane {
    /// Size of the coded area; more samples are allocated to the right and below.
    pub width: usize,
    pub height: usize,
    pub stride: usize,
    pub data: Vec<u16>,
}

impl Plane {
    /// Guarantees space for transforms up to 64x64; larger inter blocks clip to plane bounds.
    const PADDING: usize = 64;

    pub fn new(width: usize, height: usize) -> Self {
        let (stride, len) = Self::storage(width, height);
        Self { width, height, stride, data: vec![0; len] }
    }

    /// A plane whose samples `add` appends, for one row after the other.
    pub fn from_rows(
        width: usize,
        height: usize,
        mut add: impl FnMut(usize, &mut Vec<u16>),
    ) -> Self {
        let (stride, len) = Self::storage(width, height);
        let mut data = Vec::with_capacity(len);
        for y in 0..height {
            add(y, &mut data);
            assert_eq!(data.len(), y * stride + width);
            data.resize((y + 1) * stride, 0);
        }
        data.resize(len, 0);
        Self { width, height, stride, data }
    }

    /// The stride and the number of samples that a plane of this size stores.
    pub fn storage(width: usize, height: usize) -> (usize, usize) {
        let stride = (width + Self::PADDING).next_multiple_of(64);
        (stride, stride * (height + Self::PADDING))
    }

    #[inline]
    pub fn at(&self, x: usize, y: usize) -> i32 {
        self.data[y * self.stride + x].into()
    }

    pub fn row(&self, y: usize) -> &[u16] {
        &self.data[y * self.stride..][..self.width]
    }

    /// The samples from (`x`, `y`) on, with the stride of the plane.
    pub fn block_mut(&mut self, x: usize, y: usize) -> &mut [u16] {
        &mut self.data[y * self.stride + x..]
    }
}
