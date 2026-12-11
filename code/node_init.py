import numpy as np
import torch


def _read_numeric_csv(path):
    matrix = np.genfromtxt(path, delimiter=",", dtype=np.float32)
    if matrix.ndim != 2:
        raise ValueError(f"{path} must be a 2D csv matrix, got shape {matrix.shape}")
    return matrix


def load_similarity_matrix(path, expected_size, matrix_name):
    """Load a square similarity matrix and remove optional header/index cells.

    Supported formats:
    - pure matrix: [N, N]
    - pandas index + header: [N + 1, N + 1]
    - header only: [N + 1, N]
    - index only: [N, N + 1]
    """
    raw = _read_numeric_csv(path)
    shape = raw.shape

    if shape == (expected_size, expected_size):
        matrix = raw
    elif shape == (expected_size + 1, expected_size + 1):
        matrix = raw[1:, 1:]
    elif shape == (expected_size + 1, expected_size):
        matrix = raw[1:, :]
    elif shape == (expected_size, expected_size + 1):
        matrix = raw[:, 1:]
    else:
        raise ValueError(
            f"{matrix_name} similarity matrix shape mismatch. "
            f"Expected one of {(expected_size, expected_size)}, "
            f"{(expected_size + 1, expected_size + 1)}, "
            f"{(expected_size + 1, expected_size)}, "
            f"{(expected_size, expected_size + 1)}, got {shape} from {path}"
        )

    matrix = np.asarray(matrix, dtype=np.float32)
    if not np.isfinite(matrix).all():
        raise ValueError(f"{matrix_name} similarity matrix contains nan or inf: {path}")
    return matrix


def normalize_initial_embedding(embedding, emb_dim):
    """Center, variance-normalize, and rescale an initial embedding tensor."""
    emb = torch.as_tensor(embedding, dtype=torch.float32)
    if emb.ndim != 2:
        raise ValueError(f"initial embedding must be 2D, got shape {tuple(emb.shape)}")
    if emb.shape[1] != emb_dim:
        raise ValueError(
            f"initial embedding dim mismatch: expected {emb_dim}, got {emb.shape[1]}"
        )

    emb = emb - emb.mean(dim=0, keepdim=True)
    std = emb.std(dim=0, keepdim=True, unbiased=False)
    emb = emb / torch.where(std > 1e-6, std, torch.ones_like(std))

    xavier_std = np.sqrt(2.0 / float(emb.shape[0] + emb_dim))
    return emb * float(xavier_std)


def similarity_matrix_to_embedding(matrix, emb_dim):
    """Project a similarity matrix to emb_dim with SVD and Xavier-like scale."""
    num_nodes = matrix.shape[0]
    if matrix.shape[0] != matrix.shape[1]:
        raise ValueError(f"similarity matrix must be square, got {matrix.shape}")

    matrix = 0.5 * (matrix + matrix.T)
    u, s, _ = np.linalg.svd(matrix, full_matrices=False)
    rank_dim = min(emb_dim, u.shape[1])
    emb = u[:, :rank_dim] * np.sqrt(s[:rank_dim])

    if rank_dim < emb_dim:
        pad = np.zeros((num_nodes, emb_dim - rank_dim), dtype=np.float32)
        emb = np.concatenate([emb, pad], axis=1)

    return normalize_initial_embedding(emb.astype(np.float32), emb_dim)


def load_similarity_initial_embeddings(
    circ_sim_path,
    drug_sim_path,
    num_nodes_dict,
    emb_dim,
):
    circ_matrix = load_similarity_matrix(
        circ_sim_path,
        expected_size=num_nodes_dict["circ"],
        matrix_name="circ",
    )
    drug_matrix = load_similarity_matrix(
        drug_sim_path,
        expected_size=num_nodes_dict["drug"],
        matrix_name="drug",
    )

    return {
        "circ": similarity_matrix_to_embedding(circ_matrix, emb_dim),
        "drug": similarity_matrix_to_embedding(drug_matrix, emb_dim),
    }


__all__ = [
    "load_similarity_matrix",
    "normalize_initial_embedding",
    "similarity_matrix_to_embedding",
    "load_similarity_initial_embeddings",
]
