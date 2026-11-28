"""Unit tests for GTM map-quality operations: trash nodes, capacity refits, zoomed maps."""

from __future__ import annotations

import json
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest

from cs_copilot.storage import client as storage_client
from cs_copilot.tools.chemography import gtm_map_quality as mq
from cs_copilot.tools.chemography import gtm_operations
from cs_copilot.tools.chemography.gtm import GTMToolkit

N_FEATURES = 48
FAMILY_SIZE = 12


def _fake_gtm(centers: np.ndarray, *, beta: float = 1.0, basis_functions: int = 4):
    """A manifold whose node prototypes are exactly ``centers`` (phi is the identity)."""
    return SimpleNamespace(
        phi=np.eye(len(centers)),
        weights=np.asarray(centers, dtype=float),
        beta=beta,
        num_nodes=len(centers),
        num_basis_functions=basis_functions,
        basis_width=1.0,
        reg_coeff=10.0,
    )


def _families(n_families: int = 6, seed: int = 0):
    """Count fingerprints for tight chemical families: one base pattern plus small noise."""
    rng = np.random.default_rng(seed)
    bases = rng.integers(0, 4, size=(n_families, N_FEATURES)).astype(float)
    members = []
    for base in bases:
        noise = (rng.random((FAMILY_SIZE, N_FEATURES)) < 0.05).astype(float)
        members.append(base + noise)
    return bases, members


def _map_with_one_trash_node():
    """Six families in six nodes, plus node 7 holding two molecules from each family."""
    bases, members = _families()
    blocks, nodes = [], []
    for index, family in enumerate(members):
        blocks.append(family[:-2])
        nodes += [index + 1] * (FAMILY_SIZE - 2)
    blocks.append(np.vstack([family[-2:] for family in members]))
    nodes += [7] * (2 * len(members))
    X = np.vstack(blocks)
    centers = np.vstack([bases, X[-2 * len(members) :].mean(axis=0), np.zeros((2, N_FEATURES))])
    return _fake_gtm(centers), X, np.array(nodes)


def _map_with_blind_spot(scale: float = 1.0):
    """As above, but node 7's molecules sit on its prototype in descriptor space.

    Their structures (the fingerprints) still come from six different families:
    the descriptors cannot tell them apart, which is the case real maps show most.
    ``scale`` shrinks that node's descriptor vectors, as small molecules shrink a
    count fingerprint.
    """
    gtm, fingerprints, nodes = _map_with_one_trash_node()
    rng = np.random.default_rng(3)
    X = fingerprints.copy()
    mixed = nodes == 7
    gtm.weights[6] = scale * rng.integers(0, 4, size=N_FEATURES)
    X[mixed] = gtm.weights[6] + rng.normal(0.0, 0.05, size=(int(mixed.sum()), N_FEATURES))
    return gtm, X, fingerprints, nodes


@pytest.fixture
def local_storage(monkeypatch, tmp_path):
    monkeypatch.setattr(storage_client, "LOCAL_STORAGE_ROOT", tmp_path / "data")
    monkeypatch.setenv("USE_S3", "false")
    return tmp_path


class TestDiagnosis:
    def test_a_node_mixing_families_is_trash_and_tight_nodes_are_not(self):
        gtm, X, nodes = _map_with_one_trash_node()

        diagnosis = mq.diagnose_trash_nodes(gtm, X, nodes, structure_fingerprints=X)

        trash = diagnosis.nodes[diagnosis.nodes["is_trash"]]
        assert trash["node_index"].tolist() == [7]
        assert diagnosis.summary["trash_nodes"] == 1
        assert diagnosis.summary["molecules_in_trash_nodes"] == 12
        assert diagnosis.summary["fraction_in_trash_nodes"] == pytest.approx(12 / len(X))
        tight = diagnosis.nodes[~diagnosis.nodes["is_trash"]]
        assert (tight["dispersion_ratio"] < 0.5).all()
        assert trash["dispersion_ratio"].iloc[0] > 0.9

    def test_trash_nodes_sort_first_and_the_summary_is_structural(self):
        gtm, X, nodes = _map_with_one_trash_node()

        diagnosis = mq.diagnose_trash_nodes(gtm, X, nodes, structure_fingerprints=X)

        assert diagnosis.nodes["node_index"].iloc[0] == 7
        assert diagnosis.summary["reference_space"] == "structure"
        assert diagnosis.summary["similarity_metric"] == "tanimoto"
        assert (
            diagnosis.summary["within_node_similarity"]
            > diagnosis.summary["dataset_mean_similarity"]
        )
        assert {"mean_similarity", "x", "y", "on_map_edge"} <= set(diagnosis.nodes.columns)

    def test_small_nodes_are_never_judged(self):
        gtm, X, nodes = _map_with_one_trash_node()
        nodes = nodes.copy()
        nodes[-12:-8] = 8  # four strangers: below min_population

        diagnosis = mq.diagnose_trash_nodes(gtm, X, nodes, structure_fingerprints=X)

        row = diagnosis.nodes.set_index("node_index").loc[8]
        assert row["population"] == 4
        assert not row["is_trash"]

    def test_without_fingerprints_the_maps_own_space_is_used(self):
        gtm, X, nodes = _map_with_one_trash_node()

        diagnosis = mq.diagnose_trash_nodes(gtm, X, nodes)

        assert diagnosis.summary["reference_space"] == "descriptor"
        assert diagnosis.summary["similarity_metric"] == "euclidean"
        assert "within_node_similarity" not in diagnosis.summary
        assert diagnosis.nodes.loc[diagnosis.nodes["is_trash"], "node_index"].tolist() == [7]

    def test_the_diagnosis_is_deterministic(self):
        gtm, X, nodes = _map_with_one_trash_node()

        first = mq.diagnose_trash_nodes(gtm, X, nodes, structure_fingerprints=X)
        second = mq.diagnose_trash_nodes(gtm, X, nodes, structure_fingerprints=X)

        pd.testing.assert_frame_equal(first.nodes, second.nodes)
        assert first.summary == second.summary

    def test_off_manifold_ratio_is_distance_in_units_of_model_noise(self):
        centers = np.zeros((4, 10))
        centers[1] = 1.0
        gtm = _fake_gtm(centers, beta=2.0)
        X = np.vstack([centers[1], centers[1] + 1.0])

        ratios = mq.off_manifold_ratios(gtm, X, np.array([2, 2]))

        # beta * ||x - y||^2 / D = 2 * 10 / 10
        assert ratios == pytest.approx([0.0, 2.0])

    def test_a_node_of_far_molecules_is_explained_as_outliers(self):
        gtm, X, nodes = _map_with_one_trash_node()
        X = X.copy()
        X[nodes == 7] *= 6.0  # same patterns, far from every prototype

        diagnosis = mq.diagnose_trash_nodes(gtm, X, nodes, structure_fingerprints=X)

        assert diagnosis.nodes.set_index("node_index").loc[7, "off_manifold_fraction"] == 1.0
        assert diagnosis.evidence[7]["likely_causes"][0] == "off_manifold_outliers"
        assert diagnosis.summary["off_manifold_molecules"] == 12

    def test_molecules_close_to_their_node_but_unrelated_are_unresolved_chemotypes(self):
        gtm, X, fingerprints, nodes = _map_with_blind_spot()

        diagnosis = mq.diagnose_trash_nodes(gtm, X, nodes, structure_fingerprints=fingerprints)

        row = diagnosis.nodes.set_index("node_index").loc[7]
        assert row["is_trash"] and row["off_manifold_fraction"] == 0.0
        assert row["mean_off_manifold_ratio"] < 1.0
        assert row["descriptor_norm_ratio"] == pytest.approx(1.0, abs=0.2)
        assert diagnosis.evidence[7]["likely_causes"] == ["unresolved_chemotypes"]

    def test_short_descriptor_vectors_are_named_as_the_reason(self):
        gtm, X, fingerprints, nodes = _map_with_blind_spot(scale=0.2)

        diagnosis = mq.diagnose_trash_nodes(gtm, X, nodes, structure_fingerprints=fingerprints)

        row = diagnosis.nodes.set_index("node_index").loc[7]
        assert row["descriptor_norm_ratio"] < diagnosis.summary["short_vector_ratio"] < 1.0
        assert diagnosis.evidence[7]["likely_causes"] == [
            "short_descriptor_vectors",
            "unresolved_chemotypes",
        ]

    def test_evidence_lists_scaffolds_alerts_and_examples(self):
        gtm, X, fingerprints, nodes = _map_with_blind_spot()
        smiles = ["c1ccccc1CC"] * len(X)
        mixed = np.flatnonzero(nodes == 7)
        replacements = ["C[N+](C)(C)CCc1ccccc1", "O=C(O)c1ccncc1", "CCCCO"] * 4
        for row, smi in zip(mixed, replacements, strict=True):
            smiles[row] = smi

        diagnosis = mq.diagnose_trash_nodes(
            gtm, X, nodes, structure_fingerprints=fingerprints, smiles=smiles
        )

        evidence = diagnosis.evidence[7]
        assert evidence["median_heavy_atoms"] == 9.0
        assert diagnosis.summary["dataset_median_heavy_atoms"] == 8.0
        assert evidence["n_scaffolds"] == 3
        assert evidence["top_scaffold_share"] == pytest.approx(1 / 3)
        assert evidence["alert_counts"] == {"charged": 4, "very_small": 4}
        assert evidence["alert_fraction"] == pytest.approx(8 / 12)
        # One example per scaffold, so three scaffolds give three examples.
        assert [example["scaffold"] for example in evidence["examples"]] == [
            "c1ccccc1",
            "c1ccncc1",
            "(acyclic)",
        ]
        assert evidence["examples"][0]["alerts"] == ["charged"]
        assert evidence["likely_causes"] == ["structure_alerts", "unresolved_chemotypes"]

    def test_a_crowded_coherent_node_is_reported_but_is_not_trash(self):
        bases, members = _families()
        rng = np.random.default_rng(1)
        big = bases[0] + (rng.random((120, N_FEATURES)) < 0.05)
        X = np.vstack([big, *members[1:]])
        nodes = np.array([1] * 120 + [n for n in range(2, 7) for _ in range(FAMILY_SIZE)])
        gtm = _fake_gtm(np.vstack([bases, np.zeros((3, N_FEATURES))]))

        diagnosis = mq.diagnose_trash_nodes(gtm, X, nodes, structure_fingerprints=X)

        row = diagnosis.nodes.set_index("node_index").loc[1]
        assert row["is_crowded"] and not row["is_trash"]
        assert diagnosis.evidence[1]["likely_causes"] == ["crowding"]
        assert diagnosis.summary["crowded_nodes"] == 1

    @pytest.mark.parametrize(
        "kwargs, message",
        [
            ({"min_population": 1}, "min_population"),
            ({"random_bag_quantile": 0.9}, "random_bag_quantile"),
        ],
    )
    def test_invalid_settings_are_rejected(self, kwargs, message):
        gtm, X, nodes = _map_with_one_trash_node()
        with pytest.raises(ValueError, match=message):
            mq.diagnose_trash_nodes(gtm, X, nodes, **kwargs)

    def test_mismatched_inputs_are_rejected(self):
        gtm, X, nodes = _map_with_one_trash_node()
        with pytest.raises(ValueError, match="node_index has"):
            mq.diagnose_trash_nodes(gtm, X, nodes[:-1])
        with pytest.raises(ValueError, match="within 1.."):
            mq.diagnose_trash_nodes(gtm, X, nodes + 100)
        with pytest.raises(ValueError, match="too few"):
            mq.diagnose_trash_nodes(gtm, X[:10], nodes[:10])


class TestStructureAlerts:
    @pytest.mark.parametrize(
        "smiles, expected",
        [
            ("CCN(CC)CCOC(=O)c1ccccc1", []),
            ("O=[N+]([O-])c1ccccc1CCN", []),  # nitro: formal charges, net neutral
            ("C[N+](C)(C)CCOC(C)=O", ["charged"]),
            ("CC(=O)[O-].[Na+].c1ccccc1CC", ["multi_fragment", "unusual_element"]),
            ("[2H]C([2H])([2H])c1ccccc1O", ["isotope"]),
            ("CCO", ["very_small"]),
            ("C" * 80, ["very_large"]),
            ("not a smiles", ["unparsable"]),
            (None, ["unparsable"]),
        ],
    )
    def test_alerts(self, smiles, expected):
        assert mq.structure_alerts(smiles) == expected


class TestHeldoutAgreement:
    def test_new_molecules_among_their_family_score_better_than_among_strangers(self):
        _, members = _families()
        train = np.vstack([family[:8] for family in members])
        train_nodes = np.repeat(np.arange(1, 7), 8)
        heldout = np.vstack([family[8:] for family in members])
        with_family = np.repeat(np.arange(1, 7), 4)
        with_strangers = np.roll(with_family, 4)

        good = mq.heldout_node_agreement(train, train_nodes, heldout, with_family)
        bad = mq.heldout_node_agreement(train, train_nodes, heldout, with_strangers)

        assert good["dissimilarity"] < 0.5 * bad["dissimilarity"]
        assert good["dispersion_ratio"] < 0.5
        assert bad["dispersion_ratio"] == pytest.approx(1.0, abs=0.25)
        assert good["in_empty_nodes"] == 0.0

    def test_molecules_landing_in_empty_nodes_are_counted_not_scored(self):
        _, members = _families()
        train = np.vstack([family[:8] for family in members])
        train_nodes = np.repeat(np.arange(1, 7), 8)
        heldout = members[0][8:]

        result = mq.heldout_node_agreement(train, train_nodes, heldout, np.array([1, 1, 9, 9]))

        assert result["in_empty_nodes"] == 0.5
        assert result["dissimilarity"] < 0.3


class TestCapacityPlan:
    reference = {
        "nodes_sqrt": 22,
        "basis_functions_sqrt": 7,
        "basis_width": 0.5,
        "reg_coeff": 100.0,
    }

    def test_default_step_grows_the_basis_grid_by_half(self):
        candidate = mq.plan_capacity_change(self.reference)
        assert candidate == {**self.reference, "basis_functions_sqrt": 11}

    def test_only_what_is_passed_changes(self):
        candidate = mq.plan_capacity_change(self.reference, reg_coeff=1)
        assert candidate == {**self.reference, "reg_coeff": 1.0}

    def test_the_node_grid_grows_when_the_basis_grid_would_exceed_it(self):
        candidate = mq.plan_capacity_change(self.reference, basis_functions_sqrt=30)
        assert candidate["nodes_sqrt"] == 30

    def test_an_explicit_node_grid_smaller_than_the_basis_grid_is_refused(self):
        with pytest.raises(ValueError, match="cannot exceed"):
            mq.plan_capacity_change(self.reference, basis_functions_sqrt=12, nodes_sqrt=10)

    @pytest.mark.parametrize(
        "kwargs",
        [{"basis_functions_sqrt": 1}, {"basis_width": 0}, {"reg_coeff": -1}, {"nodes_sqrt": 1}],
    )
    def test_out_of_range_values_are_refused(self, kwargs):
        with pytest.raises(ValueError):
            mq.plan_capacity_change(self.reference, **kwargs)

    def test_an_unchanged_request_is_refused(self):
        with pytest.raises(ValueError, match="nothing to refit"):
            mq.plan_capacity_change(self.reference, basis_functions_sqrt=7)

    def test_hyperparameters_are_read_from_the_manifold(self):
        gtm = SimpleNamespace(num_nodes=484, num_basis_functions=49, basis_width=0.5, reg_coeff=100)
        assert mq.gtm_hyperparameters(gtm) == self.reference


class TestNodeSelection:
    def test_radius_takes_grid_neighbours_and_stops_at_the_border(self):
        # 4x4 grid, node 1 is the corner (x=1, y=1); node ids run along y first.
        assert mq.expand_node_selection([1], 16, radius=1) == [1, 2, 5, 6]
        assert mq.expand_node_selection([6], 16, radius=1) == [1, 2, 3, 5, 6, 7, 9, 10, 11]
        assert mq.expand_node_selection([6, 6, 16], 16) == [6, 16]

    def test_grid_coordinates_match_the_landscape_tables(self):
        from chemographykit.utils.density import density_to_table

        table = density_to_table(np.ones(16)).set_index("nodes")
        x, y = mq.node_grid_coordinates([1, 2, 5, 16], 16)
        assert x.tolist() == table.loc[[1, 2, 5, 16], "x"].tolist()
        assert y.tolist() == table.loc[[1, 2, 5, 16], "y"].tolist()

    @pytest.mark.parametrize("bad", [[0], [17]])
    def test_out_of_range_nodes_are_rejected(self, bad):
        with pytest.raises(ValueError, match="within 1..16"):
            mq.expand_node_selection(bad, 16)


def _blobs(n_per_blob: int = 40, n_blobs: int = 5, dims: int = 12, seed: int = 0):
    """Descriptor rows for well-separated groups, with matching count fingerprints."""
    rng = np.random.default_rng(seed)
    centres = rng.normal(0.0, 4.0, size=(n_blobs, dims))
    X = np.vstack([centre + rng.normal(0.0, 0.5, size=(n_per_blob, dims)) for centre in centres])
    patterns = rng.integers(0, 4, size=(n_blobs, N_FEATURES)).astype(float)
    fingerprints = np.vstack(
        [pattern + (rng.random((n_per_blob, N_FEATURES)) < 0.05) for pattern in patterns]
    )
    return X, fingerprints


class TestCapacityRefit:
    def test_refit_fits_the_candidate_and_reports_heldout_scores_for_both(self):
        X, fingerprints = _blobs()
        reference = mq.fit_gtm(
            X, {"nodes_sqrt": 6, "basis_functions_sqrt": 2, "basis_width": 1.0, "reg_coeff": 1.0}
        )
        nodes, _ = mq.project_nodes(reference, X)

        result = mq.refit_with_capacity(
            reference, X, nodes, structure_fingerprints=fingerprints, basis_functions_sqrt=4
        )

        report = result.report
        assert report["current_hyperparameters"]["basis_functions_sqrt"] == 2
        assert report["candidate_hyperparameters"]["basis_functions_sqrt"] == 4
        assert result.gtm.num_basis_functions == 16
        assert len(result.node_index) == len(X)
        assert report["validation"]["heldout_molecules"] == 40
        assert report["validation"]["reference_space"] == "structure"
        for label in ("current", "candidate"):
            assert 0.0 <= report["heldout"][label]["heldout_fraction_in_trash_nodes"] <= 1.0
            assert 0.0 <= report["heldout"][label]["heldout_similarity"] <= 1.0
            assert "fraction_in_trash_nodes" in report["full_data"][label]
        assert report["improves_heldout"] == (
            report["verdict_basis"]["heldout_neighbours_more_similar"]
            and report["verdict_basis"]["heldout_trash_share_not_higher"]
        )

    def test_the_verdict_needs_both_heldout_conditions(self, monkeypatch):
        X, fingerprints = _blobs()
        reference = mq.fit_gtm(
            X, {"nodes_sqrt": 6, "basis_functions_sqrt": 2, "basis_width": 1.0, "reg_coeff": 1.0}
        )
        nodes, _ = mq.project_nodes(reference, X)
        scores = iter(
            [
                {"heldout_dissimilarity": 0.40, "heldout_fraction_in_trash_nodes": 0.10},
                {"heldout_dissimilarity": 0.30, "heldout_fraction_in_trash_nodes": 0.20},
            ]
        )
        monkeypatch.setattr(mq, "_heldout_scores", lambda *args, **kwargs: next(scores))

        report = mq.refit_with_capacity(
            reference, X, nodes, structure_fingerprints=fingerprints
        ).report

        assert report["verdict_basis"] == {
            "heldout_neighbours_more_similar": True,
            "heldout_trash_share_not_higher": False,
        }
        assert report["improves_heldout"] is False

    def test_too_little_data_to_hold_out_is_refused(self):
        X, fingerprints = _blobs(n_per_blob=6)
        reference = _fake_gtm(np.zeros((16, X.shape[1])))
        with pytest.raises(ValueError, match="too few to hold out"):
            mq.refit_with_capacity(
                reference, X, np.ones(len(X), dtype=int), structure_fingerprints=fingerprints
            )


def _prepared_map(gtm, X, nodes, *, smiles=None, descriptor_type="morgan"):
    source_mols = pd.DataFrame({"node_index": nodes})
    df = pd.DataFrame({"row": np.arange(len(X))})
    if smiles is not None:
        source_mols["smi"] = smiles
        df["smi"] = smiles
    return SimpleNamespace(
        gtm=gtm,
        X=X,
        df=df,
        source_mols=source_mols,
        descriptor_type=descriptor_type,
        dataset_path="clean.csv",
        model_path="map.pkl.gz",
    )


def _toolkit_with_trash_map(*, smiles: bool = True) -> GTMToolkit:
    gtm, X, nodes = _map_with_one_trash_node()
    toolkit = GTMToolkit()
    toolkit._gtm_data = _prepared_map(
        gtm, X, nodes, smiles=["c1ccccc1CCN"] * len(X) if smiles else None
    )
    return toolkit


class TestDiagnoseTool:
    def test_requires_a_prepared_map(self):
        with pytest.raises(AttributeError, match="load_and_prep_data"):
            GTMToolkit().diagnose_trash_nodes()

    def test_reports_trash_nodes_saves_the_table_and_remembers_the_zone(self, local_storage):
        toolkit = _toolkit_with_trash_map()
        agent = SimpleNamespace(session_state={}, name="GTM Agent")

        report = json.loads(toolkit.diagnose_trash_nodes(top_n=5, agent=agent))

        assert report["summary"]["trash_nodes"] == 1
        assert [node["node_index"] for node in report["trash_nodes"]] == [7]
        assert report["trash_nodes"][0]["likely_causes"] == ["off_manifold_outliers"]
        assert report["trash_nodes"][0]["n_scaffolds"] == 1
        assert report["crowded_nodes"] == []
        table = pd.read_csv(report["node_table_path"])
        assert len(table) == report["summary"]["populated_nodes"] == 7
        memory = agent.session_state["session_objects"]
        analysis = next(iter(memory["analyses"].values()))
        assert analysis["analysis_type"] == "gtm_trash_nodes"
        assert analysis["node_table_path"] == report["node_table_path"]
        zone = next(z for z in memory["zones"].values() if z["zone_type"] == "trash")
        assert zone["node_ids"] == [7]
        assert memory["current"].get("zone") != zone["id"]

    def test_a_second_diagnosis_writes_a_new_table_version(self, local_storage):
        toolkit = _toolkit_with_trash_map()
        agent = SimpleNamespace(session_state={}, name="GTM Agent")

        first = json.loads(toolkit.diagnose_trash_nodes(agent=agent))
        second = json.loads(toolkit.diagnose_trash_nodes(agent=agent))

        assert first["node_table_path"] != second["node_table_path"]

    def test_top_n_bounds_the_page_not_the_counts(self, local_storage):
        gtm, X, nodes = _map_with_one_trash_node()
        nodes = nodes.copy()
        # Turn three family nodes into mixtures as well.
        rng = np.random.default_rng(0)
        nodes[:30] = rng.permutation(np.repeat([1, 2, 3], 10))
        toolkit = GTMToolkit()
        toolkit._gtm_data = _prepared_map(gtm, X, nodes)

        report = json.loads(toolkit.diagnose_trash_nodes(top_n=1))

        assert report["summary"]["trash_nodes"] == 4
        assert len(report["trash_nodes"]) == 1

    def test_a_map_without_smiles_is_judged_in_descriptor_space(self, local_storage):
        toolkit = _toolkit_with_trash_map(smiles=False)
        toolkit._gtm_data.descriptor_type = "peptide_latent"

        report = json.loads(toolkit.diagnose_trash_nodes())

        assert report["summary"]["reference_space"] == "descriptor"
        assert report["summary"]["similarity_metric"] == "euclidean"
        assert "examples" not in report["trash_nodes"][0]

    def test_out_of_range_top_n_is_rejected(self):
        with pytest.raises(ValueError, match="top_n"):
            _toolkit_with_trash_map().diagnose_trash_nodes(top_n=0)


def _stub_refit(monkeypatch, *, improves: bool):
    candidate = SimpleNamespace(name="candidate-map")

    def fake_refit(gtm_data, **kwargs):
        fake_refit.kwargs = kwargs
        return mq.CapacityRefit(
            gtm=candidate,
            node_index=np.ones(3, dtype=int),
            report={"improves_heldout": improves, "heldout": {}, "full_data": {}},
        )

    monkeypatch.setattr(mq, "run_capacity_refit", fake_refit)
    reloaded = SimpleNamespace(gtm=candidate, source=None)
    calls = []

    def fake_reload(dataset, model_path, gtm_model, *, descriptor_type=None, agent=None):
        calls.append((dataset, model_path, gtm_model, descriptor_type))
        return reloaded

    monkeypatch.setattr(gtm_operations, "load_and_prepare_gtm_data_with_model", fake_reload)
    return candidate, reloaded, calls, fake_refit


class TestRefitTool:
    def test_an_improving_refit_becomes_the_current_map(self, monkeypatch, local_storage):
        candidate, reloaded, calls, fake_refit = _stub_refit(monkeypatch, improves=True)
        toolkit = _toolkit_with_trash_map()
        agent = SimpleNamespace(session_state={}, name="GTM Agent")

        report = json.loads(
            toolkit.refit_gtm_with_capacity("ds", "wider", agent, basis_functions_sqrt=9)
        )

        assert report["kept"] is True
        assert report["session_keys"] == {"dataset_name": "ds", "gtm_name": "wider"}
        assert fake_refit.kwargs["basis_functions_sqrt"] == 9
        assert gtm_operations.get_session_gtm_model(agent) is candidate
        assert agent.session_state["wider"] is candidate
        assert toolkit._gtm_data is reloaded
        dataset, model_path, model, descriptor = calls[0]
        assert (dataset, model, descriptor) == ("clean.csv", candidate, "morgan")
        assert model_path.endswith("wider.pkl.gz")
        assert model_path == gtm_operations.get_session_gtm_model_path(agent)

    def test_a_refit_that_does_not_improve_changes_nothing(self, monkeypatch, local_storage):
        _, _, calls, _ = _stub_refit(monkeypatch, improves=False)
        toolkit = _toolkit_with_trash_map()
        before = toolkit._gtm_data
        agent = SimpleNamespace(session_state={}, name="GTM Agent")

        report = json.loads(toolkit.refit_gtm_with_capacity("ds", "wider", agent))

        assert report["kept"] is False
        assert "session_keys" not in report
        assert toolkit._gtm_data is before
        assert gtm_operations.get_session_gtm_model(agent) is None
        assert "wider" not in agent.session_state
        assert calls == []

    @pytest.mark.parametrize(
        "keep, improves, kept",
        [("never", True, False), ("always", False, True), ("if_better", True, True)],
    )
    def test_keep_modes(self, monkeypatch, local_storage, keep, improves, kept):
        _stub_refit(monkeypatch, improves=improves)
        toolkit = _toolkit_with_trash_map()
        agent = SimpleNamespace(session_state={}, name="GTM Agent")

        report = json.loads(toolkit.refit_gtm_with_capacity("ds", "wider", agent, keep=keep))

        assert report["kept"] is kept

    def test_invalid_arguments_are_rejected(self):
        toolkit = _toolkit_with_trash_map()
        agent = SimpleNamespace(session_state={}, name="GTM Agent")
        with pytest.raises(ValueError, match="keep must be"):
            toolkit.refit_gtm_with_capacity("ds", "wider", agent, keep="maybe")
        with pytest.raises(ValueError, match="cannot be empty"):
            toolkit.refit_gtm_with_capacity("", "wider", agent)

    def test_latent_space_maps_are_refused(self):
        toolkit = _toolkit_with_trash_map(smiles=False)
        agent = SimpleNamespace(session_state={}, name="GTM Agent")
        with pytest.raises(ValueError, match="latent-space maps"):
            toolkit.refit_gtm_with_capacity("ds", "wider", agent)


def _toolkit_with_crowded_node():
    """A real, small parent map whose node 1 is forced to hold five separate groups."""
    X, fingerprints = _blobs(n_per_blob=30)
    parent = mq.fit_gtm(
        X, {"nodes_sqrt": 4, "basis_functions_sqrt": 2, "basis_width": 1.0, "reg_coeff": 1.0}
    )
    toolkit = GTMToolkit()
    toolkit._gtm_data = _prepared_map(
        parent,
        fingerprints,
        np.ones(len(X), dtype=int),
        smiles=[f"C{'C' * (i % 7)}O" for i in range(len(X))],
    )
    return toolkit, fingerprints


class TestZoomTool:
    def test_zoom_saves_a_child_map_and_leaves_the_parent_current(self, local_storage):
        toolkit, fingerprints = _toolkit_with_crowded_node()
        parent = toolkit._gtm_data.gtm
        agent = SimpleNamespace(session_state={}, name="GTM Agent")
        gtm_operations.set_session_gtm_model(agent, parent, "parent.pkl.gz")

        report = json.loads(toolkit.zoom_gtm_nodes([1], "zoom_ds", "zoom_map", agent))

        assert report["region"] == {
            "requested_node_ids": [1],
            "node_ids": [1],
            "neighbor_radius": 0,
            "molecules": len(fingerprints),
        }
        assert report["parent"]["populated_nodes"] == 1
        assert report["child"]["populated_nodes"] > 1
        assert (
            report["child"]["within_node_similarity"] > report["parent"]["within_node_similarity"]
        )
        assert report["heldout"]["child_dissimilarity"] < report["heldout"]["parent_dissimilarity"]
        assert report["heldout"]["child_similarity"] > report["heldout"]["parent_similarity"]
        assert report["improves_heldout"] is True

        child = gtm_operations.load_gtm_model(report["model_path"])
        assert child.num_nodes == report["child"]["hyperparameters"]["nodes_sqrt"] ** 2
        assert child.descriptor_backend == "morgan"
        assert child.zoom_parent == {"model_path": "map.pkl.gz", "node_ids": [1]}
        with storage_client.S3.open(report["dataset_path"], "r") as handle:
            saved = pd.read_csv(handle, sep="\t")
        assert len(saved) == len(fingerprints)
        assert "morgan_fingerprint" in saved.columns

        assert gtm_operations.get_session_gtm_model(agent) is parent
        assert agent.session_state["zoom_map"].num_nodes == child.num_nodes
        memory = agent.session_state["session_objects"]
        zoomed = next(m for m in memory["maps"].values() if m["map_type"] == "gtm_zoom")
        assert zoomed["model_path"] == report["model_path"]
        assert memory["current"]["map"] == zoomed["related"]["parent_map_id"]
        assert memory["current"]["map"] != zoomed["id"]

    def test_a_region_with_too_few_molecules_is_refused(self, local_storage):
        toolkit, _ = _toolkit_with_crowded_node()
        agent = SimpleNamespace(session_state={}, name="GTM Agent")
        with pytest.raises(ValueError, match="needs at least"):
            toolkit.zoom_gtm_nodes([16], "zoom_ds", "zoom_map", agent)

    def test_empty_selection_and_names_are_rejected(self, local_storage):
        toolkit, _ = _toolkit_with_crowded_node()
        agent = SimpleNamespace(session_state={}, name="GTM Agent")
        with pytest.raises(ValueError, match="at least one node"):
            toolkit.zoom_gtm_nodes([], "zoom_ds", "zoom_map", agent)
        with pytest.raises(ValueError, match="cannot be empty"):
            toolkit.zoom_gtm_nodes([1], "", "zoom_map", agent)


class TestPreparedMapInputs:
    def test_morgan_maps_reuse_their_descriptors_as_fingerprints(self):
        gtm, X, nodes = _map_with_one_trash_node()
        inputs = mq.map_inputs(_prepared_map(gtm, X, nodes, smiles=["CCO"] * len(X)))
        assert inputs.structure_fingerprints is inputs.X

    def test_other_descriptors_get_fingerprints_from_smiles_once(self, monkeypatch):
        gtm, X, nodes = _map_with_one_trash_node()
        data = _prepared_map(gtm, X, nodes, smiles=["CCO"] * len(X), descriptor_type="chembed")
        calls = []

        def fake_encode(self, smiles, descriptor_type=None, **kwargs):
            calls.append(len(smiles))
            return np.ones((len(smiles), 8))

        monkeypatch.setattr(mq.MolecularDescriptorEncoder, "encode", fake_encode)

        first = mq.map_inputs(data)
        second = mq.map_inputs(data)

        assert calls == [len(X)]
        assert first.structure_fingerprints.shape == (len(X), 8)
        assert second.structure_fingerprints is first.structure_fingerprints

    def test_misaligned_descriptors_are_reported(self):
        gtm, X, nodes = _map_with_one_trash_node()
        with pytest.raises(ValueError, match="descriptor rows"):
            mq.map_inputs(_prepared_map(gtm, X[:-1], nodes))


class TestCatalogAndContracts:
    def test_the_tools_are_exposed_to_gtm_roles_through_mcp(self):
        from cs_copilot.mcp.tools_registry import all_specs

        specs = {spec.mcp_name: spec for spec in all_specs("gtm-analysis")}
        for name, method in (
            ("gtm_diagnose_trash_nodes", "diagnose_trash_nodes"),
            ("gtm_refit_with_capacity", "refit_gtm_with_capacity"),
            ("gtm_zoom_nodes", "zoom_gtm_nodes"),
        ):
            spec = specs[name]
            assert "gtm_agent" in spec.roles
            assert spec.read_only is False and spec.write_scope == "session"
            assert spec.agno_bindings == (f"cs_copilot.tools.chemography.gtm:GTMToolkit.{method}",)
            assert callable(getattr(GTMToolkit(), method))

    def test_preflight_recommends_the_diagnosis_for_map_quality(self):
        from cs_copilot.workflows import plan_chemical_space_analysis

        decision = plan_chemical_space_analysis(
            analysis_intents=["map_quality"], dataset_source="session_clean_dataset"
        )

        assert decision["can_proceed"] is True
        assert decision["recommended_next_tools"] == [
            "gtm_load_model_only",
            "gtm_load_and_prep_data",
            "gtm_diagnose_trash_nodes",
        ]

    @pytest.mark.parametrize(
        "request_text",
        [
            "Check the GTM map for trash nodes",
            "Can you zoom into the crowded region of this map?",
            "Is the map quality good enough, or do we need more basis functions?",
        ],
    )
    def test_requests_route_to_the_map_quality_catalog_entries(self, request_text):
        from cs_copilot.routing import match_request

        result = match_request(request_text)

        assert result.workflow is not None and result.workflow.slug == "gtm-map-quality"
        assert result.skills[0] == "gtm-map-quality"
        assert "chemspace_plan_analysis" in result.preflight_tools

    def test_density_requests_still_route_to_the_density_workflow(self):
        from cs_copilot.routing import match_request

        result = match_request("Show the GTM density landscape and the densest nodes")

        assert result.workflow.slug == "gtm-density-landscape"


class TestPreparedDataCarriesDescriptors:
    def test_latent_maps_keep_their_scaled_vectors(self):
        from sklearn.preprocessing import StandardScaler

        rng = np.random.default_rng(0)
        latents = rng.normal(size=(60, 6))
        scaler = StandardScaler().fit(latents)
        gtm = mq.fit_gtm(
            scaler.transform(latents),
            {"nodes_sqrt": 4, "basis_functions_sqrt": 2, "basis_width": 1.0, "reg_coeff": 1.0},
        )
        gtm.descriptor_backend = "peptide_latent"

        data = gtm_operations.populate_gtm_data_from_latent_vectors(latents, gtm, scaler)

        np.testing.assert_allclose(data.X, scaler.transform(latents))
        assert data.descriptor_type == "peptide_latent"
        diagnosis = mq.run_trash_node_diagnosis(data)
        assert diagnosis.summary["reference_space"] == "descriptor"
        assert diagnosis.summary["n_molecules"] == 60
