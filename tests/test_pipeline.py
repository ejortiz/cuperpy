import torch
from cuperpy.filtration import compute_filtration
from cuperpy.complex import build_boundary_matrix


def test_filtration_lower_star():
    image = torch.tensor([
        [3., 4., 1.],
        [2., 5., 7.]
    ])

    result = compute_filtration(image)

    expected_vertices = torch.tensor([
        [3., 4., 1.],
        [2., 5., 7.]
    ])

    expected_h_edges = torch.tensor([
        [4., 4.],
        [5., 7.]
    ])

    expected_v_edges = torch.tensor([
        [3., 5., 7.]
    ])

    expected_squares = torch.tensor([
        [5., 7.]
    ])

    assert torch.equal(result['vertices'], expected_vertices)
    assert torch.equal(result['h_edges'], expected_h_edges)
    assert torch.equal(result['v_edges'], expected_v_edges)
    assert torch.equal(result['squares'], expected_squares)

import torch
from cuperpy.filtration import compute_filtration
from cuperpy.complex import build_boundary_matrix

def test_boundary_matrix_2x3():
    # 2×3 test image
    image = torch.tensor([
        [3., 4., 1.],
        [2., 5., 7.]
    ])

    # 1) compute filtration
    filt = compute_filtration(image)

    # 2) build boundary matrix
    B, cell_index_map, filt_vals = build_boundary_matrix(filt)

    H, W = image.shape
    nV  = H * W              # vertices
    nH  = H * (W - 1)        # horizontal edges
    nVt = (H - 1) * W        # vertical edges
    nS  = (H - 1) * (W - 1)  # squares

    num_rows = nV + nH + nVt
    num_cols = num_rows + nS

    # --- Shape & density checks ---
    assert B.shape == (num_rows, num_cols)
    dense = B.to_dense()
    # Total non‐zeros = 2⋅nH + 2⋅nVt + 4⋅nS = 2*4 + 2*3 + 4*2 = 22
    assert int(dense.sum()) == 22

    # --- Spot‐check a few boundary relations ---
    # Horizontal edge at (0,0):
    h00 = cell_index_map['h_edges'][0,0].item()
    # Should bind vertices (0,0)->idx 0 and (0,1)->idx 1
    assert dense[ cell_index_map['vertices'][0,0].item(), h00 ] == 1
    assert dense[ cell_index_map['vertices'][0,1].item(), h00 ] == 1

    # Vertical edge at (0,2):
    v02 = cell_index_map['v_edges'][0,2].item()
    # Should bind vertices (0,2)->idx 2 and (1,2)->idx 5
    assert dense[ cell_index_map['vertices'][0,2].item(), v02 ] == 1
    assert dense[ cell_index_map['vertices'][1,2].item(), v02 ] == 1

    # First square at (0,0):
    s00 = cell_index_map['squares'][0,0].item()
    # Bounded by edges h_edges[0,0], h_edges[1,0], v_edges[0,0], v_edges[0,1]
    for e in (
        cell_index_map['h_edges'][0,0].item(),
        cell_index_map['h_edges'][1,0].item(),
        cell_index_map['v_edges'][0,0].item(),
        cell_index_map['v_edges'][0,1].item()
    ):
        assert dense[e, s00] == 1

    # --- Filtration values ordering ---
    # Should match: vertices, then h_edges, then v_edges, then squares, all flattened row-major
    expected = torch.cat([
        filt['vertices'].reshape(-1),
        filt['h_edges'].reshape(-1),
        filt['v_edges'].reshape(-1),
        filt['squares'].reshape(-1)
    ])
    assert torch.equal(filt_vals, expected)
