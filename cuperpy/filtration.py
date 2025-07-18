import torch


def compute_filtration(image: torch.Tensor):
    """
    Compute filtration values for 0-cells (vertices), 1-cells (edges), and 2-cells (squares)
    using lower-star filtration.

    Args:
        image (torch.Tensor): 2D tensor of shape (H, W)

    Returns:
        dict with keys:
            'vertices': (H, W) tensor
            'h_edges': (H, W-1) tensor  # horizontal edges
            'v_edges': (H-1, W) tensor  # vertical edges
            'squares': (H-1, W-1) tensor  # 2-cells
    """
    assert image.dim() == 2, "Only 2D grayscale images supported"

    vertices = image

    # Horizontal edges: max of (i,j) and (i,j+1)
    h_edges = torch.max(image[:, :-1], image[:, 1:])

    # Vertical edges: max of (i,j) and (i+1,j)
    v_edges = torch.max(image[:-1, :], image[1:, :])

    # 2-cells (squares): max of 4 corners
    tl = image[:-1, :-1]  # top-left
    tr = image[:-1, 1:]   # top-right
    bl = image[1:, :-1]   # bottom-left
    br = image[1:, 1:]    # bottom-right
    squares = torch.max(torch.max(tl, tr), torch.max(bl, br))

    return {
        'vertices': vertices,
        'h_edges': h_edges,
        'v_edges': v_edges,
        'squares': squares
    }