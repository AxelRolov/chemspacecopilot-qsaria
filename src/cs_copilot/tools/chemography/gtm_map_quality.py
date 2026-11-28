#!/usr/bin/env python
# coding: utf-8
"""
GTM map-quality operations: trash-node diagnosis, capacity refits and zoomed maps.

A two-dimensional manifold cannot keep every neighbourhood of a
high-dimensional descriptor space, so some nodes end up holding molecules that
have little to do with one another ("trash nodes"). The functions here measure
where a map does that and collect the evidence needed to say why, then offer
the two remedies that give the manifold more room: more basis functions, or a
separate map fitted on one crowded region.

Nothing in this module edits GTM weights. Weights are always fitted by
ChemographyKit's EM; what changes is the data or the hyperparameters EM is
given, and every change is scored on molecules the map was not fitted on.

The module builds on :mod:`gtm_operations` and adds no second implementation
of anything found there.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any, Optional, Sequence

import numpy as np
import pandas as pd
import torch
from rdkit import Chem
from rdkit.Chem.Scaffolds import MurckoScaffold
from scipy.spatial.distance import cdist

from cs_copilot.storage import S3
from cs_copilot.utils.logging import setup_logging

from ..chemistry.descriptors import MolecularDescriptorEncoder
from ..chemistry.similarity_toolkit import _tanimoto_matrix
from ..constants import SMILES_COLUMN
from . import gtm_operations

logger = setup_logging(suppress_warnings=True, suppress_tqdm=True)

# A node needs this many molecules before its contents can be called a random bag.
DEFAULT_MIN_POPULATION = 5
# A node is random-like unless it is tighter than all but this share of random bags.
DEFAULT_RANDOM_BAG_QUANTILE = 0.01
# A node is crowded when it holds this many times the mean populated-node population.
DEFAULT_CROWDING_FACTOR = 3.0

_REFERENCE_SAMPLE = 512
_NODE_SAMPLE_CAP = 64
_NULL_DRAWS = 200
_EVIDENCE_EXAMPLES = 5
_EVIDENCE_SCAFFOLDS = 3
# A node's vectors count as short when their median length is in the dataset's
# lowest quarter and at least this much below the dataset median.
_SHORT_VECTOR_MAX_RATIO = 0.8
# Most of a node must sit beyond the dataset's outlier fence to call it an outlier node.
_OUTLIER_NODE_FRACTION = 0.5
# Structure alerts must touch this share of a node, and this multiple of the dataset rate.
_ALERT_NODE_FRACTION = 0.25
_ALERT_ENRICHMENT = 3.0
_SMALL_MOLECULE_HEAVY_ATOMS = 8
_LARGE_MOLECULE_HEAVY_ATOMS = 70
_ORGANIC_ELEMENTS = frozenset({"H", "B", "C", "N", "O", "F", "Si", "P", "S", "Cl", "Se", "Br", "I"})


@dataclass
class TrashNodeDiagnosis:
    """Result of :func:`diagnose_trash_nodes`.

    Attributes:
        summary: Map-level counts and reference values.
        nodes: One row per populated node, most problematic first.
        molecules: One row per molecule: its node and how far it sits from it.
        evidence: Per flagged node (trash or crowded), what occupies it.
    """

    summary: dict[str, Any]
    nodes: pd.DataFrame
    molecules: pd.DataFrame
    evidence: dict[int, dict[str, Any]]


def node_centers(gtm: Any) -> np.ndarray:
    """Return node prototypes in the space the manifold was fitted in.

    Unlike :func:`gtm_operations.latent_centers_from_gtm` no scaler is
    inverted: distances to the manifold only mean something in the fitted space.
    """
    return gtm_operations._as_numpy(gtm.phi).astype(np.float64) @ gtm_operations._as_numpy(
        gtm.weights
    ).astype(np.float64)


def model_input_matrix(gtm: Any, X: np.ndarray) -> np.ndarray:
    """Return descriptors as the manifold sees them.

    ChemographyKit standardises inside the model when ``standardize=True``;
    maps fitted here pass ``standardize=False`` and are returned unchanged.
    """
    X = np.asarray(X, dtype=np.float64)
    standardizer = getattr(gtm, "_input_standardizer", None)
    if getattr(gtm, "standardize", False) and standardizer is not None:
        return gtm_operations._as_numpy(standardizer.transform(torch.from_numpy(X)))
    return X


def off_manifold_ratios(gtm: Any, X: np.ndarray, node_index: np.ndarray) -> np.ndarray:
    """Squared distance of each molecule to its node, in units of the model's noise.

    The GTM noise model expects ``beta * ||x - y_node||^2 / D`` to average 1 on
    the data it was fitted on. A molecule well above that sits in its node only
    because no other node is closer, not because the node describes it.

    Args:
        gtm: Fitted GTM.
        X: ``(n_molecules, n_features)`` descriptors, as passed to ``gtm.project``.
        node_index: 1-based most-responsible node of each molecule.
    """
    centers = node_centers(gtm)
    inputs = model_input_matrix(gtm, X)
    beta = float(gtm_operations._as_numpy(gtm.beta))
    nodes = np.asarray(node_index, dtype=int) - 1
    ratios = np.empty(len(inputs))
    for start in range(0, len(inputs), 4096):
        block = inputs[start : start + 4096] - centers[nodes[start : start + 4096]]
        ratios[start : start + 4096] = np.einsum("ij,ij->i", block, block)
    return beta * ratios / inputs.shape[1]


def _pairwise_dissimilarity(a: np.ndarray, b: np.ndarray, metric: str) -> np.ndarray:
    if metric == "tanimoto":
        return 1.0 - _tanimoto_matrix(
            np.ascontiguousarray(a, dtype=np.float64), np.ascontiguousarray(b, dtype=np.float64)
        )
    return cdist(a, b, metric=metric)


def _mean_offdiagonal(matrix: np.ndarray) -> float:
    n = len(matrix)
    return float((matrix.sum() - np.trace(matrix)) / (n * (n - 1)))


def _random_bag_thresholds(
    reference: np.ndarray,
    sizes: Sequence[int],
    quantile: float,
    rng: np.random.Generator,
) -> dict[int, float]:
    """Lower ``quantile`` of the mean pairwise dissimilarity of random bags, per size."""
    thresholds: dict[int, float] = {}
    for size in sorted({int(size) for size in sizes}):
        draw = min(size, len(reference))
        means = np.empty(_NULL_DRAWS)
        for i in range(_NULL_DRAWS):
            picked = rng.choice(len(reference), draw, replace=False)
            means[i] = _mean_offdiagonal(reference[np.ix_(picked, picked)])
        thresholds[size] = float(np.quantile(means, quantile))
    return thresholds


def structure_alerts(smiles: str) -> list[str]:
    """Name what makes a structure unusual input for a small-molecule map.

    The alerts are facts about the SMILES, not verdicts. Standardisation here
    already keeps the largest fragment and neutralises what it can, so a
    remaining charge or second fragment is something it could not resolve.
    """
    if not isinstance(smiles, str) or not smiles:
        return ["unparsable"]
    mol = Chem.MolFromSmiles(smiles)
    if mol is None:
        return ["unparsable"]
    alerts: list[str] = []
    if "." in smiles:
        alerts.append("multi_fragment")
    atoms = list(mol.GetAtoms())
    # Net charge: nitro groups and N-oxides carry formal charges and are ordinary.
    if Chem.GetFormalCharge(mol) != 0:
        alerts.append("charged")
    if any(atom.GetSymbol() not in _ORGANIC_ELEMENTS for atom in atoms):
        alerts.append("unusual_element")
    if any(atom.GetIsotope() != 0 for atom in atoms):
        alerts.append("isotope")
    if any(atom.GetNumRadicalElectrons() > 0 for atom in atoms):
        alerts.append("radical")
    heavy_atoms = mol.GetNumHeavyAtoms()
    if heavy_atoms < _SMALL_MOLECULE_HEAVY_ATOMS:
        alerts.append("very_small")
    elif heavy_atoms > _LARGE_MOLECULE_HEAVY_ATOMS:
        alerts.append("very_large")
    return alerts


def _median_heavy_atoms(smiles: Sequence[str]) -> Optional[float]:
    counts = []
    for smi in smiles:
        mol = Chem.MolFromSmiles(smi) if isinstance(smi, str) else None
        if mol is not None:
            counts.append(mol.GetNumHeavyAtoms())
    return float(np.median(counts)) if counts else None


def _scaffold(smiles: str) -> str:
    try:
        return MurckoScaffold.MurckoScaffoldSmiles(smiles) or "(acyclic)"
    except Exception:
        return "(unparsable)"


def _grid_side(n_nodes: int) -> int:
    side = math.isqrt(n_nodes)
    if side * side != n_nodes:
        raise ValueError(f"GTM node count {n_nodes} is not a square grid.")
    return side


def node_grid_coordinates(node_ids: Sequence[int], n_nodes: int) -> tuple[np.ndarray, np.ndarray]:
    """Return 1-based ``(x, y)`` grid positions, matching the landscape tables."""
    side = _grid_side(n_nodes)
    zero_based = np.asarray(node_ids, dtype=int) - 1
    return zero_based // side + 1, zero_based % side + 1


def _likely_causes(
    row: dict[str, Any], alert_baseline: float, short_vector_ratio: float
) -> list[str]:
    """Order the explanations the evidence supports; the reader weighs them."""
    causes: list[str] = []
    outliers = row["off_manifold_fraction"] >= _OUTLIER_NODE_FRACTION
    if outliers:
        causes.append("off_manifold_outliers")
    alert_fraction = row.get("alert_fraction")
    if alert_fraction is not None and alert_fraction >= max(
        _ALERT_NODE_FRACTION, _ALERT_ENRICHMENT * alert_baseline
    ):
        causes.append("structure_alerts")
    if row["is_trash"] and not outliers:
        if row["descriptor_norm_ratio"] <= short_vector_ratio:
            causes.append("short_descriptor_vectors")
        causes.append("unresolved_chemotypes")
    if row["is_crowded"]:
        causes.append("crowding")
    return causes


def diagnose_trash_nodes(
    gtm: Any,
    X: np.ndarray,
    node_index: Sequence[int],
    *,
    structure_fingerprints: Optional[np.ndarray] = None,
    smiles: Optional[Sequence[str]] = None,
    descriptor_metric: str = "euclidean",
    min_population: int = DEFAULT_MIN_POPULATION,
    random_bag_quantile: float = DEFAULT_RANDOM_BAG_QUANTILE,
    crowding_factor: float = DEFAULT_CROWDING_FACTOR,
    seed: int = 0,
) -> TrashNodeDiagnosis:
    """Find nodes whose molecules are as dissimilar as a random bag, and say what is in them.

    A populated node is a *trash node* when the mean pairwise dissimilarity of
    its molecules is not below what random bags of the same size reach in all
    but ``random_bag_quantile`` of draws. The comparison is to this dataset, so
    a focused library and a diverse one are each judged on their own scale.

    Similarity is structural (dot-product Tanimoto on Morgan counts) whenever
    ``structure_fingerprints`` are given, which keeps maps built on different
    descriptors comparable. Without them the map's own descriptor space is used.

    Args:
        gtm: Fitted GTM.
        X: ``(n_molecules, n_features)`` descriptors, as passed to ``gtm.project``.
        node_index: 1-based most-responsible node of each molecule.
        structure_fingerprints: Morgan count fingerprints, one row per molecule.
        smiles: Structures, one per molecule; enables scaffold and alert evidence.
        descriptor_metric: Metric used on ``X`` when no fingerprints are given.
        min_population: Fewest molecules for a node to be judged.
        random_bag_quantile: Share of random bags a node may fail to beat.
        crowding_factor: Multiple of the mean populated-node population that
            marks a node as crowded.
        seed: Seed for the random bags and for subsampling large nodes.

    Returns:
        The diagnosis; see :class:`TrashNodeDiagnosis`.

    Raises:
        ValueError: If the inputs disagree in length or are too few to judge.
    """
    X = np.asarray(X, dtype=np.float64)
    nodes = np.asarray(node_index, dtype=int)
    n_molecules = len(X)
    if len(nodes) != n_molecules:
        raise ValueError(f"node_index has {len(nodes)} entries for {n_molecules} molecules.")
    if smiles is not None and len(smiles) != n_molecules:
        raise ValueError(f"smiles has {len(smiles)} entries for {n_molecules} molecules.")
    if min_population < 2:
        raise ValueError("min_population must be at least 2.")
    if not 0.0 < random_bag_quantile < 0.5:
        raise ValueError("random_bag_quantile must be between 0 and 0.5.")
    if n_molecules < 4 * min_population:
        raise ValueError(
            f"{n_molecules} molecules are too few to tell a trash node from a random bag "
            f"(need at least {4 * min_population})."
        )

    n_nodes = int(gtm.num_nodes)
    if nodes.min() < 1 or nodes.max() > n_nodes:
        raise ValueError(f"node_index must be within 1..{n_nodes}.")

    if structure_fingerprints is not None:
        reference_space, metric = "structure", "tanimoto"
        features = np.asarray(structure_fingerprints, dtype=np.float64)
        if len(features) != n_molecules:
            raise ValueError(
                f"structure_fingerprints has {len(features)} rows for {n_molecules} molecules."
            )
    else:
        reference_space, metric = "descriptor", descriptor_metric
        features = model_input_matrix(gtm, X)

    rng = np.random.default_rng(seed)
    ratios = off_manifold_ratios(gtm, X, nodes)
    q1, q3 = np.quantile(ratios, [0.25, 0.75])
    off_manifold_threshold = float(q3 + 1.5 * (q3 - q1))
    off_manifold = ratios > off_manifold_threshold
    # Short vectors lie close together whatever they encode: a node of them can
    # fit well and still mix structures.
    norms = np.linalg.norm(model_input_matrix(gtm, X), axis=1)
    median_norm = float(np.median(norms)) or 1.0
    short_vector_ratio = min(float(np.quantile(norms, 0.25)) / median_norm, _SHORT_VECTOR_MAX_RATIO)

    reference_rows = rng.choice(n_molecules, min(n_molecules, _REFERENCE_SAMPLE), replace=False)
    reference = _pairwise_dissimilarity(features[reference_rows], features[reference_rows], metric)
    dataset_dissimilarity = _mean_offdiagonal(reference)
    if dataset_dissimilarity <= 0:
        raise ValueError("All molecules are identical in the reference space; nothing to judge.")

    members = pd.Series(np.arange(n_molecules)).groupby(nodes).indices
    populations = {node: len(rows) for node, rows in members.items()}
    crowded_from = max(
        float(crowding_factor) * float(np.mean(list(populations.values()))),
        2.0 * min_population,
    )
    thresholds = _random_bag_thresholds(
        reference,
        [min(size, _NODE_SAMPLE_CAP) for size in populations.values() if size >= min_population],
        random_bag_quantile,
        rng,
    )

    side = _grid_side(n_nodes)
    records: list[dict[str, Any]] = []
    for node, rows in members.items():
        population = len(rows)
        dissimilarity = float("nan")
        if population >= 2:
            sample = (
                rows
                if population <= _NODE_SAMPLE_CAP
                else rng.choice(rows, _NODE_SAMPLE_CAP, replace=False)
            )
            dissimilarity = _mean_offdiagonal(
                _pairwise_dissimilarity(features[sample], features[sample], metric)
            )
        threshold = thresholds.get(min(population, _NODE_SAMPLE_CAP))
        x, y = (node - 1) // side + 1, (node - 1) % side + 1
        records.append(
            {
                "node_index": int(node),
                "x": int(x),
                "y": int(y),
                "population": int(population),
                "mean_dissimilarity": dissimilarity,
                "dispersion_ratio": dissimilarity / dataset_dissimilarity,
                "random_bag_dissimilarity": threshold if threshold is not None else float("nan"),
                "mean_off_manifold_ratio": float(ratios[rows].mean()),
                "off_manifold_fraction": float(off_manifold[rows].mean()),
                "descriptor_norm_ratio": float(np.median(norms[rows])) / median_norm,
                "on_map_edge": bool(x in (1, side) or y in (1, side)),
                "is_trash": bool(
                    population >= min_population
                    and threshold is not None
                    and dissimilarity >= threshold
                ),
                "is_crowded": bool(population >= crowded_from),
            }
        )

    table = pd.DataFrame.from_records(records)
    if metric == "tanimoto":
        table.insert(4, "mean_similarity", 1.0 - table["mean_dissimilarity"])
    table = table.sort_values(
        ["is_trash", "population", "node_index"], ascending=[False, False, True]
    ).reset_index(drop=True)

    evidence: dict[int, dict[str, Any]] = {}
    flagged = table[table["is_trash"] | table["is_crowded"]]
    alert_baseline, dataset_heavy_atoms = 0.0, None
    if smiles is not None:
        baseline_rows = rng.choice(n_molecules, min(n_molecules, 1000), replace=False)
        alert_baseline = float(np.mean([bool(structure_alerts(smiles[i])) for i in baseline_rows]))
        dataset_heavy_atoms = _median_heavy_atoms([smiles[i] for i in baseline_rows])
    for row in flagged.to_dict(orient="records"):
        rows = members[row["node_index"]]
        entry: dict[str, Any] = {}
        if smiles is not None:
            node_smiles = [smiles[i] for i in rows]
            alerts = [structure_alerts(smi) for smi in node_smiles]
            counts = pd.Series([name for found in alerts for name in found]).value_counts()
            node_scaffolds = pd.Series([_scaffold(smi) for smi in node_smiles])
            scaffolds = node_scaffolds.value_counts()
            # One molecule per scaffold, most frequent scaffolds first: what the
            # node mostly holds, not five copies of one series.
            first_of_scaffold = node_scaffolds.drop_duplicates().index
            order = (
                node_scaffolds.loc[first_of_scaffold]
                .map(scaffolds)
                .sort_values(ascending=False, kind="stable")
                .index[:_EVIDENCE_EXAMPLES]
            )
            entry = {
                "median_heavy_atoms": _median_heavy_atoms(node_smiles),
                "alert_fraction": float(np.mean([bool(found) for found in alerts])),
                "alert_counts": {name: int(count) for name, count in counts.items()},
                "n_scaffolds": int(scaffolds.size),
                "top_scaffold_share": float(scaffolds.iloc[0] / len(rows)),
                "top_scaffolds": [
                    {"scaffold": scaffold, "count": int(count)}
                    for scaffold, count in scaffolds.head(_EVIDENCE_SCAFFOLDS).items()
                ],
                "examples": [
                    {
                        "smiles": node_smiles[i],
                        "scaffold": node_scaffolds[i],
                        "off_manifold_ratio": round(float(ratios[rows][i]), 3),
                        "alerts": alerts[i],
                    }
                    for i in order
                ],
            }
        entry["likely_causes"] = _likely_causes(
            {**row, **entry}, alert_baseline, short_vector_ratio
        )
        evidence[int(row["node_index"])] = entry

    trash = table[table["is_trash"]]
    crowded = table[table["is_crowded"]]
    judged = table[table["population"] >= 2]
    occupancy = table["population"].to_numpy(dtype=float) / n_molecules
    summary: dict[str, Any] = {
        "n_molecules": int(n_molecules),
        "n_nodes": n_nodes,
        "populated_nodes": int(len(table)),
        "occupancy_entropy": float(-(occupancy * np.log(occupancy)).sum() / math.log(n_nodes)),
        "reference_space": reference_space,
        "similarity_metric": metric,
        "min_population": int(min_population),
        "random_bag_quantile": float(random_bag_quantile),
        "dataset_mean_dissimilarity": dataset_dissimilarity,
        "within_node_dissimilarity": float(
            np.average(judged["mean_dissimilarity"], weights=judged["population"])
        ),
        "trash_nodes": int(len(trash)),
        "molecules_in_trash_nodes": int(trash["population"].sum()),
        "fraction_in_trash_nodes": float(trash["population"].sum() / n_molecules),
        "crowded_nodes": int(len(crowded)),
        "molecules_in_crowded_nodes": int(crowded["population"].sum()),
        "crowded_from_population": float(crowded_from),
        "mean_off_manifold_ratio": float(ratios.mean()),
        "off_manifold_threshold": off_manifold_threshold,
        "off_manifold_molecules": int(off_manifold.sum()),
        "short_vector_ratio": short_vector_ratio,
        "structure_alert_baseline": alert_baseline if smiles is not None else None,
        "dataset_median_heavy_atoms": dataset_heavy_atoms,
    }
    if metric == "tanimoto":
        summary["dataset_mean_similarity"] = 1.0 - dataset_dissimilarity
        summary["within_node_similarity"] = 1.0 - summary["within_node_dissimilarity"]

    molecules = pd.DataFrame(
        {"node_index": nodes, "off_manifold_ratio": ratios, "off_manifold": off_manifold}
    )
    return TrashNodeDiagnosis(summary=summary, nodes=table, molecules=molecules, evidence=evidence)


def heldout_node_agreement(
    train_features: np.ndarray,
    train_nodes: Sequence[int],
    heldout_features: np.ndarray,
    heldout_nodes: Sequence[int],
    *,
    metric: str = "tanimoto",
    n_nodes: Optional[int] = None,
    seed: int = 0,
) -> dict[str, float]:
    """Score a map on molecules it was not fitted on.

    Each held-out molecule is compared with the fitted molecules that share its
    node. A map that only memorised its training set places new molecules among
    strangers, which this exposes and training-set statistics cannot.

    A molecule landing in a node no fitted molecule occupies is compared with
    the nearest occupied node on the grid when ``n_nodes`` is given, as someone
    reading the map would do. Without it such molecules are left unscored.
    Either way their share is reported, so a map that scatters molecules over
    empty nodes cannot look good by leaving them out.

    Args:
        train_features: Reference-space rows of the molecules the map was fitted on.
        train_nodes: Their 1-based nodes.
        heldout_features: Reference-space rows of the held-out molecules.
        heldout_nodes: Their 1-based nodes on the same map.
        metric: ``"tanimoto"`` for fingerprints, otherwise a scipy ``cdist`` metric.
        n_nodes: Size of the square node grid.
        seed: Seed for subsampling large nodes.

    Returns:
        ``dissimilarity`` (mean over held-out molecules, lower is better),
        ``dispersion_ratio`` (the same relative to random pairs) and
        ``in_empty_nodes`` (share landing where no fitted molecule sits).
    """
    rng = np.random.default_rng(seed)
    train_features = np.asarray(train_features, dtype=np.float64)
    heldout_features = np.asarray(heldout_features, dtype=np.float64)
    members = pd.Series(np.arange(len(train_features))).groupby(np.asarray(train_nodes)).indices
    arrivals = pd.Series(np.arange(len(heldout_features))).groupby(np.asarray(heldout_nodes))
    occupied = np.array(sorted(members))
    occupied_xy = None
    if n_nodes is not None:
        occupied_xy = np.column_stack(node_grid_coordinates(occupied, n_nodes))

    per_molecule = np.full(len(heldout_features), np.nan)
    in_empty = np.zeros(len(heldout_features), dtype=bool)
    for node, rows in arrivals.indices.items():
        residents = members.get(node)
        if residents is None:
            in_empty[rows] = True
            if occupied_xy is None:
                continue
            here = np.column_stack(node_grid_coordinates([node], n_nodes))
            nearest = occupied[np.argmin(((occupied_xy - here) ** 2).sum(axis=1))]
            residents = members[nearest]
        if len(residents) > _NODE_SAMPLE_CAP:
            residents = rng.choice(residents, _NODE_SAMPLE_CAP, replace=False)
        per_molecule[rows] = _pairwise_dissimilarity(
            heldout_features[rows], train_features[residents], metric
        ).mean(axis=1)

    reference_rows = rng.choice(
        len(train_features), min(len(train_features), _REFERENCE_SAMPLE), replace=False
    )
    baseline = _mean_offdiagonal(
        _pairwise_dissimilarity(
            train_features[reference_rows], train_features[reference_rows], metric
        )
    )
    scored = ~np.isnan(per_molecule)
    dissimilarity = float(per_molecule[scored].mean()) if scored.any() else float("nan")
    return {
        "dissimilarity": dissimilarity,
        "dispersion_ratio": dissimilarity / baseline if baseline > 0 else float("nan"),
        "in_empty_nodes": float(in_empty.mean()),
    }


# =============================================================================
# Capacity: refit with other hyperparameters and score the change on held-out data
# =============================================================================

HYPERPARAMETER_NAMES = ("nodes_sqrt", "basis_functions_sqrt", "basis_width", "reg_coeff")
KEEP_MODES = ("if_better", "always", "never")
DEFAULT_VALIDATION_FRACTION = 0.2
_MIN_VALIDATION_MOLECULES = 20
_CAPACITY_STEP = 1.5
_FINAL_MAX_ITER = 300


def gtm_hyperparameters(gtm: Any) -> dict[str, Any]:
    """Read the grid, basis and regularisation settings a manifold was fitted with."""
    return {
        "nodes_sqrt": _grid_side(int(gtm.num_nodes)),
        "basis_functions_sqrt": _grid_side(int(gtm.num_basis_functions)),
        "basis_width": float(gtm.basis_width),
        "reg_coeff": float(gtm.reg_coeff),
    }


def plan_capacity_change(
    reference: dict[str, Any],
    *,
    basis_functions_sqrt: Optional[int] = None,
    nodes_sqrt: Optional[int] = None,
    basis_width: Optional[float] = None,
    reg_coeff: Optional[float] = None,
) -> dict[str, Any]:
    """Return the candidate hyperparameters for a refit.

    With no explicit value the basis-function grid grows by half, which is the
    plain "add capacity" step. ChemographyKit needs no more basis functions
    than nodes, so the node grid grows with it when it has to.

    Raises:
        ValueError: If a value is out of range or nothing would change.
    """
    candidate = dict(reference)
    requested = {
        "basis_functions_sqrt": basis_functions_sqrt,
        "nodes_sqrt": nodes_sqrt,
        "basis_width": basis_width,
        "reg_coeff": reg_coeff,
    }
    if all(value is None for value in requested.values()):
        candidate["basis_functions_sqrt"] = math.ceil(
            _CAPACITY_STEP * reference["basis_functions_sqrt"]
        )
    for name, value in requested.items():
        if value is not None:
            candidate[name] = int(value) if name.endswith("_sqrt") else float(value)

    if candidate["basis_functions_sqrt"] < 2 or candidate["nodes_sqrt"] < 2:
        raise ValueError("nodes_sqrt and basis_functions_sqrt must be at least 2.")
    if candidate["basis_width"] <= 0 or candidate["reg_coeff"] < 0:
        raise ValueError("basis_width must be positive and reg_coeff non-negative.")
    if candidate["basis_functions_sqrt"] > candidate["nodes_sqrt"]:
        if nodes_sqrt is not None:
            raise ValueError(
                f"basis_functions_sqrt ({candidate['basis_functions_sqrt']}) cannot exceed "
                f"nodes_sqrt ({candidate['nodes_sqrt']})."
            )
        candidate["nodes_sqrt"] = candidate["basis_functions_sqrt"]
    if all(candidate[name] == reference[name] for name in HYPERPARAMETER_NAMES):
        raise ValueError("The requested hyperparameters equal the current map's; nothing to refit.")
    return candidate


def _fit_device() -> str:
    if torch.cuda.is_available():
        try:
            torch.tensor([1.0]).cuda()
            return "cuda"
        except Exception as exc:
            logger.warning(f"CUDA available but not functional: {exc}. Falling back to CPU.")
    return "cpu"


def fit_gtm(X: np.ndarray, hyperparameters: dict[str, Any], *, standardize: bool = False) -> Any:
    """Fit a GTM with explicit hyperparameters, as :func:`gtm_operations.optimize_gtm` does."""
    from chemographykit.gtm import GTM

    gtm = GTM(
        num_nodes=hyperparameters["nodes_sqrt"] ** 2,
        num_basis_functions=hyperparameters["basis_functions_sqrt"] ** 2,
        basis_width=hyperparameters["basis_width"],
        reg_coeff=hyperparameters["reg_coeff"],
        max_iter=_FINAL_MAX_ITER,
        device=_fit_device(),
        standardize=standardize,
        pca_scale=True,
        pca_engine="torch",
    )
    gtm.fit(torch.from_numpy(np.asarray(X, dtype=np.float64)))
    return gtm


def project_nodes(gtm: Any, X: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Return each molecule's 1-based node and its log-likelihood under the map."""
    responsibilities, log_likelihoods = gtm.project(
        torch.from_numpy(np.asarray(X, dtype=np.float64))
    )
    return gtm_operations._as_numpy(responsibilities).argmax(axis=1) + 1, gtm_operations._as_numpy(
        log_likelihoods
    )


def _quality_snapshot(summary: dict[str, Any]) -> dict[str, Any]:
    keys = (
        "populated_nodes",
        "occupancy_entropy",
        "trash_nodes",
        "molecules_in_trash_nodes",
        "fraction_in_trash_nodes",
        "crowded_nodes",
        "within_node_dissimilarity",
        "within_node_similarity",
        "mean_off_manifold_ratio",
    )
    return {key: summary[key] for key in keys if key in summary}


def _heldout_scores(
    hyperparameters: dict[str, Any],
    X: np.ndarray,
    features: np.ndarray,
    metric: str,
    fit_rows: np.ndarray,
    heldout_rows: np.ndarray,
    *,
    structural: bool,
    standardize: bool,
    min_population: int,
    seed: int,
) -> dict[str, float]:
    gtm = fit_gtm(X[fit_rows], hyperparameters, standardize=standardize)
    fit_nodes, _ = project_nodes(gtm, X[fit_rows])
    heldout_nodes, heldout_llh = project_nodes(gtm, X[heldout_rows])
    diagnosis = diagnose_trash_nodes(
        gtm,
        X[fit_rows],
        fit_nodes,
        structure_fingerprints=features[fit_rows] if structural else None,
        descriptor_metric=metric,
        min_population=min_population,
        seed=seed,
    )
    trash = diagnosis.nodes.loc[diagnosis.nodes["is_trash"], "node_index"].to_numpy()
    agreement = heldout_node_agreement(
        features[fit_rows],
        fit_nodes,
        features[heldout_rows],
        heldout_nodes,
        metric=metric,
        n_nodes=int(gtm.num_nodes),
        seed=seed,
    )
    scores = {
        "heldout_fraction_in_trash_nodes": float(np.isin(heldout_nodes, trash).mean()),
        "heldout_dissimilarity": agreement["dissimilarity"],
        "heldout_in_empty_nodes": agreement["in_empty_nodes"],
        "heldout_log_likelihood": float(heldout_llh.mean()),
    }
    if metric == "tanimoto":
        scores["heldout_similarity"] = 1.0 - agreement["dissimilarity"]
    return scores


@dataclass
class CapacityRefit:
    """Result of :func:`refit_with_capacity`.

    Attributes:
        gtm: The candidate map, fitted on every molecule.
        node_index: 1-based node of every molecule on the candidate map.
        report: Hyperparameters, held-out scores and full-data diagnosis of
            both maps, plus the verdict.
    """

    gtm: Any
    node_index: np.ndarray
    report: dict[str, Any]


def refit_with_capacity(
    reference_gtm: Any,
    X: np.ndarray,
    reference_nodes: Sequence[int],
    *,
    structure_fingerprints: Optional[np.ndarray] = None,
    descriptor_metric: str = "euclidean",
    basis_functions_sqrt: Optional[int] = None,
    nodes_sqrt: Optional[int] = None,
    basis_width: Optional[float] = None,
    reg_coeff: Optional[float] = None,
    validation_fraction: float = DEFAULT_VALIDATION_FRACTION,
    min_population: int = DEFAULT_MIN_POPULATION,
    seed: int = 0,
) -> CapacityRefit:
    """Refit a map with other hyperparameters and say whether the change helped.

    A more flexible manifold always fits its own training molecules better, so
    the fit-set numbers cannot decide anything. Both settings are therefore
    also fitted on the same random part of the data and scored on the rest.
    The candidate *improves* the map only if held-out molecules land among
    more similar neighbours and no more of them land in trash nodes.

    Args:
        reference_gtm: The current map; its hyperparameters are the baseline.
        X: ``(n_molecules, n_features)`` descriptors, as passed to ``gtm.project``.
        reference_nodes: 1-based node of every molecule on the current map.
        structure_fingerprints: Morgan count fingerprints for structural scoring.
        descriptor_metric: Metric used on ``X`` when no fingerprints are given.
        basis_functions_sqrt: Side of the basis-function grid. With no explicit
            hyperparameter at all, the current side grows by half.
        nodes_sqrt: Side of the node grid.
        basis_width: Basis width factor.
        reg_coeff: Regularisation coefficient.
        validation_fraction: Share of molecules held out for scoring.
        min_population: Fewest molecules for a node to be judged.
        seed: Seed for the split and the diagnosis.

    Returns:
        The candidate map and the comparison; see :class:`CapacityRefit`.

    Raises:
        ValueError: If the hyperparameters are invalid or the data too small to split.
    """
    X = np.asarray(X, dtype=np.float64)
    reference = gtm_hyperparameters(reference_gtm)
    candidate = plan_capacity_change(
        reference,
        basis_functions_sqrt=basis_functions_sqrt,
        nodes_sqrt=nodes_sqrt,
        basis_width=basis_width,
        reg_coeff=reg_coeff,
    )
    if not 0.05 <= validation_fraction <= 0.5:
        raise ValueError("validation_fraction must be between 0.05 and 0.5.")
    n_heldout = int(round(validation_fraction * len(X)))
    if n_heldout < _MIN_VALIDATION_MOLECULES or len(X) - n_heldout < 4 * min_population:
        raise ValueError(
            f"{len(X)} molecules are too few to hold out {validation_fraction:.0%} for scoring."
        )

    structural = structure_fingerprints is not None
    metric = "tanimoto" if structural else descriptor_metric
    standardize = bool(getattr(reference_gtm, "standardize", False))
    features = (
        np.asarray(structure_fingerprints, dtype=np.float64)
        if structural
        else model_input_matrix(reference_gtm, X)
    )

    order = np.random.default_rng(seed).permutation(len(X))
    heldout_rows, fit_rows = order[:n_heldout], order[n_heldout:]
    heldout = {
        label: _heldout_scores(
            params,
            X,
            features,
            metric,
            fit_rows,
            heldout_rows,
            structural=structural,
            standardize=standardize,
            min_population=min_population,
            seed=seed,
        )
        for label, params in (("current", reference), ("candidate", candidate))
    }

    candidate_gtm = fit_gtm(X, candidate, standardize=standardize)
    candidate_nodes, _ = project_nodes(candidate_gtm, X)
    full = {}
    for label, gtm, nodes in (
        ("current", reference_gtm, np.asarray(reference_nodes, dtype=int)),
        ("candidate", candidate_gtm, candidate_nodes),
    ):
        full[label] = _quality_snapshot(
            diagnose_trash_nodes(
                gtm,
                X,
                nodes,
                structure_fingerprints=features if structural else None,
                descriptor_metric=metric,
                min_population=min_population,
                seed=seed,
            ).summary
        )

    tighter = (
        heldout["candidate"]["heldout_dissimilarity"] < heldout["current"]["heldout_dissimilarity"]
    )
    no_more_trash = (
        heldout["candidate"]["heldout_fraction_in_trash_nodes"]
        <= heldout["current"]["heldout_fraction_in_trash_nodes"]
    )
    report = {
        "current_hyperparameters": reference,
        "candidate_hyperparameters": candidate,
        "validation": {
            "heldout_molecules": int(n_heldout),
            "fitted_molecules": int(len(fit_rows)),
            "seed": int(seed),
            "similarity_metric": metric,
            "reference_space": "structure" if structural else "descriptor",
        },
        "heldout": heldout,
        "full_data": full,
        "improves_heldout": bool(tighter and no_more_trash),
        "verdict_basis": {
            "heldout_neighbours_more_similar": bool(tighter),
            "heldout_trash_share_not_higher": bool(no_more_trash),
        },
    }
    return CapacityRefit(gtm=candidate_gtm, node_index=candidate_nodes, report=report)


# =============================================================================
# Zoom: a separate map for one region of the parent map
# =============================================================================

MIN_ZOOM_MOLECULES = 30


def expand_node_selection(node_ids: Sequence[int], n_nodes: int, radius: int = 0) -> list[int]:
    """Return ``node_ids`` plus every node within ``radius`` grid steps of one of them."""
    side = _grid_side(n_nodes)
    if radius < 0:
        raise ValueError("neighbor_radius must be non-negative.")
    selected: set[int] = set()
    for node in node_ids:
        node = int(node)
        if not 1 <= node <= n_nodes:
            raise ValueError(f"Node identifiers must be within 1..{n_nodes}; got {node}.")
        row, column = divmod(node - 1, side)
        for d_row in range(-radius, radius + 1):
            for d_column in range(-radius, radius + 1):
                r, c = row + d_row, column + d_column
                if 0 <= r < side and 0 <= c < side:
                    selected.add(r * side + c + 1)
    return sorted(selected)


def zone_quality(
    features: np.ndarray, node_index: Sequence[int], *, metric: str = "tanimoto", seed: int = 0
) -> dict[str, float]:
    """Population-weighted within-node dissimilarity of a set of molecules on some map."""
    rng = np.random.default_rng(seed)
    features = np.asarray(features, dtype=np.float64)
    weighted, weight = 0.0, 0
    members = pd.Series(np.arange(len(features))).groupby(np.asarray(node_index)).indices
    for rows in members.values():
        if len(rows) < 2:
            continue
        sample = (
            rows if len(rows) <= _NODE_SAMPLE_CAP else rng.choice(rows, _NODE_SAMPLE_CAP, False)
        )
        weighted += len(rows) * _mean_offdiagonal(
            _pairwise_dissimilarity(features[sample], features[sample], metric)
        )
        weight += len(rows)
    dissimilarity = weighted / weight if weight else float("nan")
    quality = {"populated_nodes": int(len(members)), "within_node_dissimilarity": dissimilarity}
    if metric == "tanimoto":
        quality["within_node_similarity"] = 1.0 - dissimilarity
    return quality


# =============================================================================
# Operations on a prepared map (what GTMToolkit delegates to)
# =============================================================================

_NOT_LOADED = "Data not loaded. Call load_and_prep_data() first."
_FINGERPRINT_CACHE = "_structure_fingerprints"


@dataclass
class MapInputs:
    """What the map-quality operations need from a prepared ``GTMData``."""

    gtm: Any
    X: np.ndarray
    node_index: np.ndarray
    smiles: Optional[list[str]]
    structure_fingerprints: Optional[np.ndarray]
    descriptor_metric: str
    descriptor_type: Optional[str]


def _descriptor_kind(descriptor_type: Optional[str]) -> Optional[str]:
    if not descriptor_type:
        return None
    try:
        return MolecularDescriptorEncoder(descriptor_type).default_descriptor
    except ValueError:
        return str(descriptor_type)  # peptide latents are not a descriptor alias


def map_inputs(gtm_data: Any) -> MapInputs:
    """Collect the model, descriptors, node assignments and structures of a prepared map.

    Structural fingerprints are the map's own descriptors when it was fitted on
    Morgan counts, and are computed from the SMILES otherwise. A map with no
    SMILES (a peptide latent map) is judged in its own descriptor space.

    Raises:
        AttributeError: If no dataset has been projected onto a map yet.
    """
    gtm = getattr(gtm_data, "gtm", None)
    source_mols = getattr(gtm_data, "source_mols", None)
    X = getattr(gtm_data, "X", None)
    if gtm is None or source_mols is None or X is None or "node_index" not in source_mols:
        raise AttributeError(_NOT_LOADED)
    X = np.asarray(X, dtype=np.float64)
    node_index = source_mols["node_index"].to_numpy(dtype=int)
    if len(X) != len(node_index):
        raise ValueError(
            f"The prepared map has {len(X)} descriptor rows for {len(node_index)} molecules. "
            "Call load_and_prep_data() again."
        )

    descriptor_type = getattr(gtm_data, "descriptor_type", None) or getattr(
        gtm, "descriptor_backend", None
    )
    kind = _descriptor_kind(descriptor_type)
    smiles = (
        source_mols[SMILES_COLUMN].astype(str).tolist() if SMILES_COLUMN in source_mols else None
    )

    fingerprints = None
    if kind == "morgan":
        fingerprints = X
    elif smiles is not None:
        fingerprints = getattr(gtm_data, _FINGERPRINT_CACHE, None)
        if fingerprints is None or len(fingerprints) != len(smiles):
            fingerprints = MolecularDescriptorEncoder("morgan").encode(smiles).astype(np.float64)
            setattr(gtm_data, _FINGERPRINT_CACHE, fingerprints)

    descriptor_metric = "euclidean"
    if fingerprints is None and kind is not None:
        try:
            descriptor_metric = gtm_operations.resolve_neighborhood_metric(kind)
        except ValueError:
            pass
    return MapInputs(
        gtm=gtm,
        X=X,
        node_index=node_index,
        smiles=smiles,
        structure_fingerprints=fingerprints,
        descriptor_metric=descriptor_metric,
        descriptor_type=descriptor_type,
    )


def run_trash_node_diagnosis(
    gtm_data: Any,
    *,
    min_population: int = DEFAULT_MIN_POPULATION,
    seed: int = 0,
) -> TrashNodeDiagnosis:
    """Diagnose the dataset currently projected onto the toolkit's map."""
    inputs = map_inputs(gtm_data)
    return diagnose_trash_nodes(
        inputs.gtm,
        inputs.X,
        inputs.node_index,
        structure_fingerprints=inputs.structure_fingerprints,
        smiles=inputs.smiles,
        descriptor_metric=inputs.descriptor_metric,
        min_population=min_population,
        seed=seed,
    )


def save_node_quality_table(diagnosis: TrashNodeDiagnosis, *, agent: Any = None) -> str:
    """Write the full per-node table as a versioned artifact and return its path."""
    path = S3.first_free_path(
        gtm_operations.chemical_space_artifact_path(
            "gtm_node_quality.csv", "gtm", "diagnostics", agent=agent
        )
    )
    with S3.open(path, "w") as handle:
        diagnosis.nodes.to_csv(handle, index=False)
    return S3.path(path)


def _rounded(value: Any) -> Any:
    if isinstance(value, (bool, np.bool_)):
        return bool(value)
    if isinstance(value, (float, np.floating)):
        return None if math.isnan(value) else round(float(value), 4)
    if isinstance(value, (int, np.integer)):
        return int(value)
    if isinstance(value, dict):
        return {key: _rounded(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [_rounded(item) for item in value]
    return value


def trash_node_report(
    diagnosis: TrashNodeDiagnosis,
    *,
    top_n: int = 10,
    node_table_path: Optional[str] = None,
) -> dict[str, Any]:
    """Return a bounded, JSON-ready view of a diagnosis: summary plus the worst nodes."""
    if not 1 <= top_n <= 50:
        raise ValueError("top_n must be 1..50.")

    def page(rows: pd.DataFrame) -> list[dict[str, Any]]:
        return [
            _rounded({**row, **diagnosis.evidence.get(int(row["node_index"]), {})})
            for row in rows.head(top_n).to_dict(orient="records")
        ]

    nodes = diagnosis.nodes
    crowded_only = nodes[nodes["is_crowded"] & ~nodes["is_trash"]].sort_values(
        "population", ascending=False
    )
    return {
        "summary": _rounded(diagnosis.summary),
        "trash_nodes": page(nodes[nodes["is_trash"]]),
        "crowded_nodes": page(crowded_only),
        "node_table_path": node_table_path,
    }


def run_capacity_refit(
    gtm_data: Any,
    *,
    basis_functions_sqrt: Optional[int] = None,
    nodes_sqrt: Optional[int] = None,
    basis_width: Optional[float] = None,
    reg_coeff: Optional[float] = None,
    validation_fraction: float = DEFAULT_VALIDATION_FRACTION,
    min_population: int = DEFAULT_MIN_POPULATION,
    seed: int = 0,
) -> CapacityRefit:
    """Refit the toolkit's map on its projected dataset with other hyperparameters.

    Raises:
        ValueError: For a latent-space map, whose scaler and session keys a
            refit would leave behind.
    """
    inputs = map_inputs(gtm_data)
    if inputs.smiles is None or getattr(inputs.gtm, "latent_scaler", None) is not None:
        raise ValueError(
            "Capacity refits are available for maps built from SMILES descriptors; "
            "latent-space maps are retrained with train_gtm_on_latent_space."
        )
    result = refit_with_capacity(
        inputs.gtm,
        inputs.X,
        inputs.node_index,
        structure_fingerprints=inputs.structure_fingerprints,
        descriptor_metric=inputs.descriptor_metric,
        basis_functions_sqrt=basis_functions_sqrt,
        nodes_sqrt=nodes_sqrt,
        basis_width=basis_width,
        reg_coeff=reg_coeff,
        validation_fraction=validation_fraction,
        min_population=min_population,
        seed=seed,
    )
    kind = _descriptor_kind(inputs.descriptor_type)
    if kind is not None:
        result.gtm.descriptor_backend = kind
    result.report = _rounded(result.report)
    return result


@dataclass
class ZoomedMap:
    """Result of :func:`run_zoom`.

    Attributes:
        gtm: The child map, fitted only on the molecules of the selected region.
        df: Those molecules, descriptor column included.
        report: Region, child hyperparameters and parent-versus-child scores.
    """

    gtm: Any
    df: pd.DataFrame
    report: dict[str, Any]


def run_zoom(
    gtm_data: Any,
    node_ids: Sequence[int],
    *,
    neighbor_radius: int = 0,
    strategy: str = "low",
    validation_fraction: float = DEFAULT_VALIDATION_FRACTION,
    agent: Any = None,
    seed: int = 0,
) -> ZoomedMap:
    """Fit a child map on the molecules of one region of the toolkit's map.

    The child sees only the region, so it spends its whole grid on differences
    the parent had to squeeze into a few nodes. It is a second map, not a
    replacement: the parent stays the session's current map.

    A child map always spreads its own molecules over more nodes, so the
    comparison that counts is made on held-out molecules of the region: are
    their node-mates more similar on the child than they were on the parent?
    The parent was fitted with those molecules and the child was not, so the
    comparison leans towards the parent. Regions of fewer than about 50
    molecules are too small to hold any out, and get no verdict.

    Args:
        gtm_data: Prepared map with its projected dataset.
        node_ids: 1-based parent nodes that define the region.
        neighbor_radius: Also take nodes within this many grid steps.
        strategy: Hyperparameter search effort for the child (``"low"``,
            ``"medium"`` or ``"high"``), as for ``gtm_optimization``.
        validation_fraction: Share of the region held out for the comparison.
        agent: Optional agent whose session resolves descriptor settings.
        seed: Seed for the held-out split.

    Raises:
        ValueError: If the region holds too few molecules or the map is a
            latent-space map.
    """
    inputs = map_inputs(gtm_data)
    df = getattr(gtm_data, "df", None)
    latent_map = getattr(inputs.gtm, "latent_scaler", None) is not None
    if inputs.smiles is None or df is None or latent_map:
        raise ValueError("Zoomed maps are available for maps built from SMILES descriptors.")
    if not node_ids:
        raise ValueError("node_ids must name at least one node.")
    n_nodes = int(inputs.gtm.num_nodes)
    zone = expand_node_selection(node_ids, n_nodes, neighbor_radius)
    rows = np.flatnonzero(np.isin(inputs.node_index, zone))
    if len(rows) < MIN_ZOOM_MOLECULES:
        raise ValueError(
            f"Nodes {zone} hold {len(rows)} molecules; a zoomed map needs at least "
            f"{MIN_ZOOM_MOLECULES}. Select more nodes or raise neighbor_radius."
        )

    structural = inputs.structure_fingerprints is not None
    metric = "tanimoto" if structural else inputs.descriptor_metric
    features = (
        inputs.structure_fingerprints if structural else model_input_matrix(inputs.gtm, inputs.X)
    )
    zone_X, zone_features = inputs.X[rows], features[rows]
    parent_nodes = inputs.node_index[rows]

    kind = _descriptor_kind(inputs.descriptor_type)
    column = (
        MolecularDescriptorEncoder(kind).column_name() if kind in ("morgan", "chembed") else None
    )
    child_df, child, score = gtm_operations.optimize_gtm(
        df.iloc[rows].reset_index(drop=True),
        SMILES_COLUMN,
        strategy=strategy,
        descriptor_type=inputs.descriptor_type,
        agent=agent,
        X=zone_X,
        descriptor_column=column,
    )
    child_nodes, _ = project_nodes(child, zone_X)
    child_summary = diagnose_trash_nodes(
        child,
        zone_X,
        child_nodes,
        structure_fingerprints=zone_features if structural else None,
        descriptor_metric=metric,
        seed=seed,
    ).summary

    report: dict[str, Any] = {
        "region": {
            "requested_node_ids": [int(node) for node in node_ids],
            "node_ids": zone,
            "neighbor_radius": int(neighbor_radius),
            "molecules": int(len(rows)),
        },
        "similarity_metric": metric,
        "parent": zone_quality(zone_features, parent_nodes, metric=metric, seed=seed),
        "child": {
            "hyperparameters": gtm_hyperparameters(child),
            "strategy": strategy,
            "entropy": float(score),
            **_quality_snapshot(child_summary),
        },
    }

    n_heldout = int(round(validation_fraction * len(rows)))
    if n_heldout >= _MIN_VALIDATION_MOLECULES // 2 and len(rows) - n_heldout >= 20:
        order = np.random.default_rng(seed).permutation(len(rows))
        heldout, fitted = order[:n_heldout], order[n_heldout:]
        partial = fit_gtm(zone_X[fitted], gtm_hyperparameters(child))
        partial_fit_nodes, _ = project_nodes(partial, zone_X[fitted])
        partial_heldout_nodes, _ = project_nodes(partial, zone_X[heldout])
        on_child = heldout_node_agreement(
            zone_features[fitted],
            partial_fit_nodes,
            zone_features[heldout],
            partial_heldout_nodes,
            metric=metric,
            n_nodes=int(partial.num_nodes),
            seed=seed,
        )
        on_parent = heldout_node_agreement(
            zone_features[fitted],
            parent_nodes[fitted],
            zone_features[heldout],
            parent_nodes[heldout],
            metric=metric,
            n_nodes=n_nodes,
            seed=seed,
        )
        report["heldout"] = {
            "molecules": int(n_heldout),
            "parent_dissimilarity": on_parent["dissimilarity"],
            "child_dissimilarity": on_child["dissimilarity"],
            "child_in_empty_nodes": on_child["in_empty_nodes"],
        }
        if metric == "tanimoto":
            report["heldout"]["parent_similarity"] = 1.0 - on_parent["dissimilarity"]
            report["heldout"]["child_similarity"] = 1.0 - on_child["dissimilarity"]
        report["improves_heldout"] = bool(on_child["dissimilarity"] < on_parent["dissimilarity"])
    else:
        report["heldout"] = None
        report["improves_heldout"] = None

    if kind is not None:
        child.descriptor_backend = kind
    child.zoom_parent = {
        "model_path": getattr(gtm_data, "model_path", None),
        "node_ids": zone,
    }
    return ZoomedMap(gtm=child, df=child_df, report=_rounded(report))
