import torch
from cuperpy.filtration import compute_filtration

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