import torch

def build_boundary_matrix(filtration: dict):
    """
    Vectorized construction of the boundary matrix in COO format.

    Args:
        filtration (dict): Output from `compute_filtration`, containing:
            'vertices': (H, W) tensor
            'h_edges': (H, W-1) tensor
            'v_edges': (H-1, W) tensor
            'squares': (H-1, W-1) tensor

    Returns:
        boundary_matrix (torch.sparse.FloatTensor): Sparse binary matrix (rows = 0D+1D cells, cols = 1D+2D cells)
        cell_index_map (dict): Maps each cell type to its global index tensor
        filtration_values (torch.Tensor): 1D tensor of filtration values in global cell order
    """
    vertices = filtration['vertices']
    h_edges = filtration['h_edges']
    v_edges = filtration['v_edges']
    squares = filtration['squares']

    H, W = vertices.shape
    nV = H * W
    nH = h_edges.numel()
    nVt = v_edges.numel()
    nS = squares.numel()

    # build index tensors
    vidx = torch.arange(nV, device=vertices.device).view(H, W)
    hidx = torch.arange(nH, device=vertices.device).view(H, W-1)   + nV
    vidx2 = torch.arange(nVt, device=vertices.device).view(H-1, W) + nV + nH
    sidx = torch.arange(nS, device=vertices.device).view(H-1, W-1) + nV + nH + nVt

    cell_index_map = {
        'vertices': vidx,
        'h_edges': hidx,
        'v_edges': vidx2,
        'squares': sidx
    }

    # ----- Edges → vertices -----
    # Horizontal edges
    I, J = torch.meshgrid(torch.arange(H, device=vertices.device),
                          torch.arange(W-1, device=vertices.device),
                          indexing='ij')
    e_h = hidx[I, J]                       # (H, W-1)
    v1 = vidx[I, J]
    v2 = vidx[I, J+1]
    row_h = torch.stack([v1, v2], dim=0).flatten()
    col_h = e_h.repeat(2, 1).flatten()

    # Vertical edges
    I2, J2 = torch.meshgrid(torch.arange(H-1, device=vertices.device),
                            torch.arange(W, device=vertices.device),
                            indexing='ij')
    e_v  = vidx2[I2, J2]                   # (H-1, W)
    w1 = vidx[I2, J2]
    w2 = vidx[I2+1, J2]
    row_v = torch.stack([w1, w2], dim=0).flatten()
    col_v = e_v.repeat(2, 1).flatten()

    # ----- Squares → edges -----
    I3, J3 = torch.meshgrid(torch.arange(H-1, device=vertices.device),
                            torch.arange(W-1, device=vertices.device),
                            indexing='ij')
    s  = sidx[I3, J3]                      # (H-1, W-1)
    top    = hidx[I3, J3]
    bottom = hidx[I3+1, J3]
    left   = vidx2[I3, J3]
    right  = vidx2[I3, J3+1]
    # stack 4 boundaries per square
    row_s = torch.stack([top, bottom, left, right], dim=0).flatten()
    col_s = s.repeat(4, 1).flatten()

    # concatenate all
    rows = torch.cat([row_h, row_v, row_s])
    cols = torch.cat([col_h, col_v, col_s])
    vals = torch.ones_like(rows, dtype=torch.float32)

    num_rows = nV + nH + nVt
    num_cols = num_rows + nS

    boundary_matrix = torch.sparse_coo_tensor(
        torch.stack([rows, cols], dim=0),
        vals,
        (num_rows, num_cols)
    ).coalesce()

    # filtration values in the same global order
    filtration_values = torch.cat([
        vertices.reshape(-1),
        h_edges.reshape(-1),
        v_edges.reshape(-1),
        squares.reshape(-1)
    ])

    return boundary_matrix, cell_index_map, filtration_values
