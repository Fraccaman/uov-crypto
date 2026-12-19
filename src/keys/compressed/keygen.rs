//! Key generation (Algorithm 2 of the paper).

use alloc::{boxed::Box, vec, vec::Vec};
use core::marker::PhantomData;

use shake::digest::{ExtendableOutput, Update, XofReader};

use crate::{
    expander::PublicExpander,
    field, linalg, mq,
    params::{Layout, Params, Sizes, prescribed_in_column},
    secret::SecretBytes,
};

/// Domain separator from uncompressed key generation, so that one secret seed
/// never yields two oil spaces under the same public seed.
const DOMAIN: u8 = 0x01;

/// Expansion of the public seed into `P1`, `P2` and the targets `R`.
pub(crate) struct Public {
    pub(crate) p1: Vec<u8>,
    pub(crate) p2: Vec<u8>,
    pub(crate) r: Vec<u8>,
}

impl Public {
    pub(super) fn expand<P: Params>(public_seed: &[u8]) -> Self {
        let mut p1 = vec![0u8; P::P1_LEN + P::P2_LEN + P::R_LEN];
        P::Expander::expand(public_seed, &mut p1);
        let mut p2 = p1.split_off(P::P1_LEN);
        let r = p2.split_off(P::P2_LEN);
        Self { p1, p2, r }
    }
}

pub(super) struct Generated {
    pub(super) public_seed: Box<[u8]>,
    /// Packed, column-major.
    pub(super) o: SecretBytes,
    pub(super) public: Public,
}

/// Derives the public seed and the stream that the oil space is sampled from.
pub(super) fn secret_stream<P: Params>(seed: &[u8]) -> (Box<[u8]>, impl XofReader) {
    let mut xof = P::Xof::default().chain([DOMAIN]).chain(seed).finalize_xof();
    let mut public_seed = vec![0u8; P::PUBLIC_SEED_LEN].into_boxed_slice();
    xof.read(&mut public_seed);
    (public_seed, xof)
}

/// Generates the key for a secret seed, or returns `None` if a linear system
/// is singular.
///
/// `None` is slightly more likely than in the paper, because of the random
/// equations that pad underdetermined systems.
pub(super) fn generate<P: Params>(seed: &[u8]) -> Option<Generated> {
    let (public_seed, mut xof) = secret_stream::<P>(seed);
    let public = Public::expand::<P>(&public_seed);

    let mut oil = OilSpace::<P>::new(&public, random_elements::<P>(&mut xof, P::V));
    oil.solve_padded_columns(&mut xof)?;
    oil.solve_full_columns()?;
    let o = oil.pack();

    Some(Generated {
        public_seed,
        o,
        public,
    })
}

/// Samples `len` elements, unpacked.
fn random_elements<P: Params>(xof: &mut impl XofReader, len: usize) -> SecretBytes {
    let mut packed = SecretBytes::zeros(field::packed_len::<P::Field>(len));
    xof.read(&mut packed);
    field::unpack::<P::Field>(&packed, len)
}

/// The oil space, solved column by column.
///
/// Column `j` must bring the first `n_j` coordinates of column `j` of `P3` to
/// their targets. These equations are linear given the earlier columns, which
/// alone determine the matrix. The right-hand side also depends on the targets
/// and on column `j` of `P2`.
struct OilSpace<'a, P: Params> {
    public: &'a Public,
    /// Solved columns, unpacked.
    columns: Vec<SecretBytes>,
    /// Columns of `S = (P1 + P1^T) O + P2` (`L_i` in the paper) that the
    /// equations use.
    s_columns: Vec<SecretBytes>,
    _params: PhantomData<P>,
}

impl<'a, P: Params> OilSpace<'a, P> {
    /// Number of columns with fewer equations than unknowns. The equations use
    /// exactly as many columns of `S`.
    const PADDED_COLUMNS: usize = {
        let t = P::V.div_ceil(P::M);
        if t < P::M { t } else { P::M }
    };

    /// Starts from the first column, which is unconstrained.
    fn new(public: &'a Public, first: SecretBytes) -> Self {
        let mut this = Self {
            public,
            columns: Vec::with_capacity(P::M),
            s_columns: Vec::with_capacity(Self::PADDED_COLUMNS),
            _params: PhantomData,
        };
        this.push_padded(first);
        this
    }

    fn push_padded(&mut self, column: SecretBytes) {
        let Public { p1, p2, .. } = self.public;
        let j = self.columns.len();
        self.s_columns.push(mq::s_column::<P>(p1, p2, j, &column));
        self.columns.push(column);
    }

    /// Solves the underdetermined columns, padding each system with random
    /// equations to select a uniform solution.
    fn solve_padded_columns(&mut self, xof: &mut impl XofReader) -> Option<()> {
        let v = P::V;
        for j in 1..Self::PADDED_COLUMNS {
            let mut system = SecretBytes::zeros(linalg::system_len::<P::Field>(v, 1));
            let (a, b) = system.split_at_mut(v * P::V_BYTES);
            self.add_matrix(j, a);
            self.add_constants(j, b);
            for equation in prescribed_in_column(j, P::M, v)..v {
                let row = random_elements::<P>(xof, v + 1);
                for (column, &x) in a.chunks_exact_mut(P::V_BYTES).zip(row.iter()) {
                    field::add_at::<P::Field>(column, equation, x);
                }
                field::add_at::<P::Field>(b, equation, row[v]);
            }
            self.push_padded(linalg::solve::<P::Field>(&mut system, v, v)?);
        }
        Some(())
    }

    /// Solves the remaining columns. All have `V` equations and the same
    /// matrix, so they share one elimination.
    fn solve_full_columns(&mut self) -> Option<()> {
        let (first, v) = (Self::PADDED_COLUMNS, P::V);
        let count = P::M - first;
        if count == 0 {
            return Some(());
        }
        let mut system = SecretBytes::zeros(linalg::system_len::<P::Field>(v, count));
        let (a, b) = system.split_at_mut(v * P::V_BYTES);
        self.add_matrix(first, a);
        for (j, b) in (first..P::M).zip(b.chunks_exact_mut(P::V_BYTES)) {
            self.add_constants(j, b);
        }
        let solutions = linalg::solve::<P::Field>(&mut system, v, v)?;
        self.columns
            .extend(solutions.chunks_exact(v).map(SecretBytes::copy_of));
        Some(())
    }

    /// Adds the matrix for column `j` to `a`, as `V` packed columns.
    fn add_matrix(&self, j: usize, a: &mut [u8]) {
        for (equation, i, k) in equations::<P>(j) {
            let s_column = &self.s_columns[i];
            for (column, entry) in a
                .chunks_exact_mut(P::V_BYTES)
                .zip(s_column.chunks_exact(P::M_BYTES))
            {
                field::add_at::<P::Field>(column, equation, field::get::<P::Field>(entry, k));
            }
        }
    }

    /// Adds the right-hand side for column `j` to the packed vector `b`.
    fn add_constants(&self, j: usize, b: &mut [u8]) {
        let Public { p2, r, .. } = self.public;
        // Signs are irrelevant in characteristic 2.
        let first_target = (1..j).map(|j| prescribed_in_column(j, P::M, P::V)).sum();
        let count = prescribed_in_column(j, P::M, P::V);
        field::add_run::<P::Field>(b, 0, r, first_target, count);

        // Constant terms for row i: o_i^T * P2 * e_j.
        let rows = count.div_ceil(P::M);
        let constants: Vec<SecretBytes> = self.columns[..rows]
            .iter()
            .map(|o_i| mq::p2_column_dot::<P>(p2, j, o_i))
            .collect();
        for (equation, i, k) in equations::<P>(j) {
            field::add_at::<P::Field>(b, equation, field::get::<P::Field>(&constants[i], k));
        }
    }

    fn pack(&self) -> SecretBytes {
        debug_assert_eq!(self.columns.len(), P::M);
        let mut packed = SecretBytes::zeros(P::O_LEN);
        for (column, out) in self.columns.iter().zip(packed.chunks_exact_mut(P::V_BYTES)) {
            out.copy_from_slice(&field::pack::<P::Field>(column));
        }
        packed
    }
}

/// Equations for column `j`, as triples of the equation index, row `i` of `P3`
/// and coordinate `k` of its m-vector.
fn equations<P: Params>(j: usize) -> impl Iterator<Item = (usize, usize, usize)> {
    (0..prescribed_in_column(j, P::M, P::V)).map(|c| (c, c / P::M, c % P::M))
}
