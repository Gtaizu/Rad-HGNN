import argparse
import os

import dgl
import numpy as np
import pandas as pd
import torch


def read_csv(data_dir, filename):
    path = os.path.join(data_dir, filename)
    if not os.path.exists(path):
        raise FileNotFoundError(f"Missing data file: {path}")
    return pd.read_csv(path)


def read_optional_csv(data_dir, filename):
    path = os.path.join(data_dir, filename)
    if os.path.exists(path):
        return pd.read_csv(path)
    return None


def infer_node_count_from_table(df, id_candidates):
    if df is None:
        return None

    normalized = {str(col).strip().lower(): col for col in df.columns}
    for candidate in id_candidates:
        col = normalized.get(candidate.lower())
        if col is not None:
            return int(df[col].astype(int).max()) + 1 if len(df) > 0 else 0
    return None


def load_edge_tensors(df, src_col, dst_col):
    missing = [col for col in [src_col, dst_col] if col not in df.columns]
    if missing:
        raise ValueError(f"Missing columns {missing}. Available columns: {list(df.columns)}")

    src = torch.tensor(df[src_col].astype(int).values, dtype=torch.long)
    dst = torch.tensor(df[dst_col].astype(int).values, dtype=torch.long)
    return src, dst


def load_assoc_matrix(path):
    mat = np.loadtxt(path)
    src, dst = np.where(mat == 1)
    return torch.tensor(src, dtype=torch.long), torch.tensor(dst, dtype=torch.long), mat.shape


def max_node_id(*tensors):
    max_id = -1
    for tensor in tensors:
        if tensor is None or tensor.numel() == 0:
            continue
        max_id = max(max_id, int(tensor.max().item()))
    return max_id


def infer_num_nodes(default_num=None, *tensors):
    inferred = max_node_id(*tensors) + 1
    if default_num is None:
        return inferred
    return max(default_num, inferred)


def build_full_graph(data_dir):
    circ_mirna_df = read_csv(data_dir, "circRNA_miRNA.csv")
    mirna_gene_df = read_csv(data_dir, "miRNA_gene.csv")
    gene_drug_df = read_csv(data_dir, "gene_drug.csv")

    circ_disease_df = read_csv(data_dir, "circRNA_disease.csv")
    mirna_disease_df = read_csv(data_dir, "miRNA_disease.csv")
    drug_disease_df = read_csv(data_dir, "drug_disease.csv")

    gene_pathway_df = read_csv(data_dir, "gene-pathway.csv")
    drug_pathway_df = read_csv(data_dir, "drug-pathway.csv")
    disease_pathway_df = read_csv(data_dir, "disease-pathway.csv")

    gene_df = read_optional_csv(data_dir, "gene.csv")
    disease_df = read_optional_csv(data_dir, "disease.csv")
    pathway_df = read_optional_csv(data_dir, "pathway.csv")

    cm_src, cm_dst = load_edge_tensors(circ_mirna_df, "circRNA_id", "miRNA_id")
    mg_src, mg_dst = load_edge_tensors(mirna_gene_df, "miRNA_id", "gene_id")
    gd_src, gd_dst = load_edge_tensors(gene_drug_df, "gene_id", "drug_id")

    cdi_src, cdi_dst = load_edge_tensors(circ_disease_df, "circRNA_id", "disease_id")
    mdi_src, mdi_dst = load_edge_tensors(mirna_disease_df, "miRNA_id", "disease_id")
    ddi_src, ddi_dst = load_edge_tensors(drug_disease_df, "drug_id", "disease_id")

    gp_src, gp_dst = load_edge_tensors(gene_pathway_df, "gene_id", "pathway_id")
    dp_src, dp_dst = load_edge_tensors(drug_pathway_df, "drug_id", "pathway_id")
    dip_src, dip_dst = load_edge_tensors(disease_pathway_df, "disease_id", "pathway_id")

    cd_src, cd_dst, (num_circ, num_drug) = load_assoc_matrix(
        os.path.join(data_dir, "association.txt")
    )

    num_gene_from_table = infer_node_count_from_table(gene_df, ["gene_id"])
    num_disease_from_table = infer_node_count_from_table(disease_df, ["disease_id"])
    num_pathway_from_table = infer_node_count_from_table(pathway_df, ["pathway_id"])

    num_nodes_dict = {
        "circ": infer_num_nodes(num_circ, cm_src, cd_src, cdi_src),
        "miRNA": infer_num_nodes(None, cm_dst, mg_src, mdi_src),
        "gene": infer_num_nodes(num_gene_from_table, mg_dst, gd_src, gp_src),
        "drug": infer_num_nodes(num_drug, cd_dst, gd_dst, ddi_src, dp_src),
        "disease": infer_num_nodes(num_disease_from_table, cdi_dst, mdi_dst, ddi_dst, dip_src),
        "pathway": infer_num_nodes(num_pathway_from_table, gp_dst, dp_dst, dip_dst),
    }

    graph_data = {
        ("circ", "circ_drug", "drug"): (cd_src, cd_dst),
        ("circ", "circ_miRNA", "miRNA"): (cm_src, cm_dst),
        ("miRNA", "miRNA_gene", "gene"): (mg_src, mg_dst),
        ("gene", "gene_drug", "drug"): (gd_src, gd_dst),
        ("circ", "circ_disease", "disease"): (cdi_src, cdi_dst),
        ("miRNA", "miRNA_disease", "disease"): (mdi_src, mdi_dst),
        ("drug", "drug_disease", "disease"): (ddi_src, ddi_dst),
        ("gene", "gene_pathway", "pathway"): (gp_src, gp_dst),
        ("drug", "drug_pathway", "pathway"): (dp_src, dp_dst),
        ("disease", "disease_pathway", "pathway"): (dip_src, dip_dst),

        ("drug", "rev_circ_drug", "circ"): (cd_dst, cd_src),
        ("miRNA", "rev_circ_miRNA", "circ"): (cm_dst, cm_src),
        ("gene", "rev_miRNA_gene", "miRNA"): (mg_dst, mg_src),
        ("drug", "rev_gene_drug", "gene"): (gd_dst, gd_src),
        ("disease", "rev_circ_disease", "circ"): (cdi_dst, cdi_src),
        ("disease", "rev_miRNA_disease", "miRNA"): (mdi_dst, mdi_src),
        ("disease", "rev_drug_disease", "drug"): (ddi_dst, ddi_src),
        ("pathway", "rev_gene_pathway", "gene"): (gp_dst, gp_src),
        ("pathway", "rev_drug_pathway", "drug"): (dp_dst, dp_src),
        ("pathway", "rev_disease_pathway", "disease"): (dip_dst, dip_src),
    }

    return dgl.heterograph(graph_data, num_nodes_dict=num_nodes_dict)


def print_graph_summary(name, graph):
    print(f">> {name}")
    print(graph)


def build_and_save(data_dir, save_path):
    print(">> Building full graph...")
    graph = build_full_graph(data_dir)
    print_graph_summary("Full graph", graph)

    save_dir = os.path.dirname(save_path)
    if save_dir:
        os.makedirs(save_dir, exist_ok=True)

    print(">> Saving graph...")
    dgl.save_graphs(save_path, [graph])
    print(">> Done! Saved to:", save_path)


def parse_args():
    parser = argparse.ArgumentParser(description="Build the Rad-HGNN heterograph from CSV files.")
    parser.add_argument("--data_dir", default="./data")
    parser.add_argument("--save_path", default="./heterograph_with_reverse.bin")
    return parser.parse_args()


if __name__ == "__main__":
    args = parse_args()
    build_and_save(
        data_dir=args.data_dir,
        save_path=args.save_path,
    )
