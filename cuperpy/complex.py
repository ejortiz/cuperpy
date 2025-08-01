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
    horizontal_edges = filtration['h_edges']
    vertical_edges = filtration['v_edges']
    squares = filtration['squares']

    height, width = vertices.shape
    num_vertices = height * width
    num_horizontal_edges = horizontal_edges.numel()
    num_vertical_edges = vertical_edges.numel()
    num_squares = squares.numel()

    # build index tensors
    vertex_indices = torch.arange(num_vertices, device=vertices.device).view(height, width)
    horizontal_edge_indices = torch.arange(num_horizontal_edges, device=vertices.device).view(height, width-1) + num_vertices
    vertical_edge_indices = torch.arange(num_vertical_edges, device=vertices.device).view(height-1, width) + num_vertices + num_horizontal_edges
    square_indices = torch.arange(num_squares, device=vertices.device).view(height-1, width-1) + num_vertices + num_horizontal_edges + num_vertical_edges

    cell_index_map = {
        'vertices': vertex_indices,
        'horizontal_edges': horizontal_edge_indices,
        'vertical_edges': vertical_edge_indices,
        'squares': square_indices
    }

    # ----- Edges → vertices -----
    # Horizontal edges boundaries
    row_grid_h, col_grid_h = torch.meshgrid(
        torch.arange(height, device=vertices.device),
        torch.arange(width-1, device=vertices.device),
        indexing='ij'
    )
    horiz_edges_flat = horizontal_edge_indices[row_grid_h, col_grid_h]            # (H, W-1)
    vert1_horiz = vertex_indices[row_grid_h, col_grid_h]
    vert2_horiz = vertex_indices[row_grid_h, col_grid_h + 1]
    boundary_rows_horiz = torch.stack([vert1_horiz, vert2_horiz], dim=0).flatten()
    boundary_cols_horiz = horiz_edges_flat.repeat(2, 1).flatten()

    # Vertical edges boundaries
    row_grid_v, col_grid_v = torch.meshgrid(
        torch.arange(height - 1, device=vertices.device),
        torch.arange(width, device=vertices.device),
        indexing='ij'
    )
    vert_edges_flat = vertical_edge_indices[row_grid_v, col_grid_v]               # (H-1, W)
    vert1_vert = vertex_indices[row_grid_v, col_grid_v]
    vert2_vert = vertex_indices[row_grid_v + 1, col_grid_v]
    boundary_rows_vert = torch.stack([vert1_vert, vert2_vert], dim=0).flatten()
    boundary_cols_vert = vert_edges_flat.repeat(2, 1).flatten()

    # ----- Squares → edges -----
    row_grid_s, col_grid_s = torch.meshgrid(
        torch.arange(height - 1, device=vertices.device),
        torch.arange(width - 1, device=vertices.device),
        indexing='ij'
    )
    squares_flat = square_indices[row_grid_s, col_grid_s]                         # (H-1, W-1)
    # Edges surrounding each square: top, bottom (horizontal edges), left, right (vertical edges)
    top_edges = horizontal_edge_indices[row_grid_s, col_grid_s]
    bottom_edges = horizontal_edge_indices[row_grid_s + 1, col_grid_s]
    left_edges = vertical_edge_indices[row_grid_s, col_grid_s]
    right_edges = vertical_edge_indices[row_grid_s, col_grid_s + 1]

    boundary_rows_squares = torch.stack([top_edges, bottom_edges, left_edges, right_edges], dim=0).flatten()
    boundary_cols_squares = squares_flat.repeat(4, 1).flatten()

    # concatenate all boundaries
    all_boundary_rows = torch.cat([boundary_rows_horiz, boundary_rows_vert, boundary_rows_squares])
    all_boundary_cols = torch.cat([boundary_cols_horiz, boundary_cols_vert, boundary_cols_squares])
    all_boundary_vals = torch.ones_like(all_boundary_rows, dtype=torch.float32)

    num_rows = num_vertices + num_horizontal_edges + num_vertical_edges
    num_cols = num_rows + num_squares

    boundary_matrix = torch.sparse_coo_tensor(
        torch.stack([all_boundary_rows, all_boundary_cols], dim=0),
        all_boundary_vals,
        (num_rows, num_cols)
    ).coalesce()

    filtration_values = torch.cat([
        vertices.reshape(-1),
        horizontal_edges.reshape(-1),
        vertical_edges.reshape(-1),
        squares.reshape(-1)
    ])

    return boundary_matrix, cell_index_map, filtration_values