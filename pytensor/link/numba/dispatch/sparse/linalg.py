# TODO: Implement SparseBlockDiagonal natively. Build CSR/CSC directly
# without a COO intermediate or a dense output. For CSR, offset column
# indices by preceding widths and indptr by preceding nnz. Swap axes for
# CSC. Handle mixed formats, 1D rows and both index widths. Match SciPy's
# duplicate handling and explicit zeros in dense blocks.
