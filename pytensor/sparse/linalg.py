# TODO: Start each docstring summary on the same line as the opening quotes.
# Leave a blank line between the summary and any further details.

from typing import Literal

import scipy.sparse

from pytensor.graph import Apply
from pytensor.sparse import as_sparse_or_tensor_variable, matrix
from pytensor.tensor import TensorVariable
from pytensor.tensor.linalg.constructors import (
    BaseBlockDiagonal,
)
from pytensor.tensor.linalg.dtype_utils import _largest_common_dtype


class SparseBlockDiagonal(BaseBlockDiagonal):
    __props__ = (
        "n_inputs",
        "format",
    )

    def __init__(self, n_inputs: int, format: Literal["csc", "csr"] = "csc"):
        super().__init__(n_inputs)
        self.format = format

    def make_node(self, *matrices):
        # TODO: Add a sparse-specific input checker. BaseBlockDiagonal requires
        # 2D inputs. Also accept 1D CSR and dense vectors as single rows.
        # Use (1, n) for vectors in infer_shape and sum known dimensions
        # independently for the static output shape, as in BlockDiagonal.
        matrices = self._validate_and_prepare_inputs(
            matrices, as_sparse_or_tensor_variable
        )
        dtype = _largest_common_dtype(matrices)
        # TODO: Return a sparse array if any block is a sparse array or all
        # blocks are dense. Otherwise return a sparse matrix, even if some
        # blocks are dense. Decide this from the symbolic inputs.
        out_type = matrix(format=self.format, dtype=dtype)

        return Apply(self, matrices, [out_type])

    def perform(self, node, inputs, output_storage, params=None):
        dtype = node.outputs[0].type.dtype
        # TODO: Pass dtype directly to scipy.sparse.block_diag to avoid the
        # extra astype copy. Reshape dense vectors to rows locally. For all
        # dense inputs, explicitly request array semantics (e.g. pass one
        # block as a sparse array). SciPy is changing its default here.
        output_storage[0][0] = scipy.sparse.block_diag(
            inputs, format=self.format
        ).astype(dtype)

    # TODO: Override BaseBlockDiagonal.pullback. Its ix_ indices trigger
    # unsupported advanced indexing on sparse gradients. Use contiguous
    # gz[r0:r1, c0:c1] slices with cumulative row and column offsets.
    # Restore each input's rank, dense or sparse representation, sparse
    # format and matrix or array type. Only densify individual blocks as needed.


# TODO: Document 1D rows and 2D blocks, the output family rules and the
# actual CSC default. Remove the reference to the nonexistent sparse flag
# and the suggestion that batched inputs are supported.
def block_diag(*matrices: TensorVariable, format: Literal["csc", "csr"] = "csc"):
    r"""
    Construct a block diagonal matrix from a sequence of input matrices.

    Given the inputs `A`, `B` and `C`, the output will have these arrays arranged on the diagonal:

    [[A, 0, 0],
     [0, B, 0],
     [0, 0, C]]

    Parameters
    ----------
    A, B, C ... : tensors
        Input tensors to form the block diagonal matrix. last two dimensions of the inputs will be used, and all
        inputs should have at least 2 dimensins.

        Note that the input matrices need not be sparse themselves, and will be automatically converted to the
        requested format if they are not.

    format: str, optional
        The format of the output sparse matrix. One of 'csr' or 'csc'. Default is 'csr'. Ignored if sparse=False.

    Returns
    -------
    out: sparse matrix tensor
        Symbolic sparse matrix in the specified format.

    Examples
    --------
    Create a sparse block diagonal matrix from two sparse 2x2 matrices:

    .. testcode::
        import numpy as np
        from pytensor.sparse.linalg import block_diag
        from scipy.sparse import csr_matrix

        A = csr_matrix([[1, 2], [3, 4]])
        B = csr_matrix([[5, 6], [7, 8]])
        result_sparse = block_diag(A, B, format='csr')

        print(result_sparse)
        print(result_sparse.toarray().eval())

    .. testoutput::

        SparseVariable{csr,int64}
        [[1 2 0 0]
         [3 4 0 0]
         [0 0 5 6]
         [0 0 7 8]]

    """
    # TODO: This returns a tuple. For a single block, return a symbolic 2D
    # sparse result in the requested format and family. Convert dense inputs
    # and treat vectors as rows. Only reuse a block if it already matches.
    if len(matrices) == 1:
        return matrices

    _sparse_block_diagonal = SparseBlockDiagonal(n_inputs=len(matrices), format=format)
    return _sparse_block_diagonal(*matrices)
