---
name: gtm-map-quality
description: Find trash nodes on a GTM map, work out why they formed, and relieve them by adding capacity or zooming into crowded regions, with every change scored on held-out molecules.
metadata:
  title: GTM map quality
  status: stable
  version: 2.0.0
  depends_on: []
  profiles:
    - gtm-analysis
  permissions:
    - compute:execute
    - artifact:read
    - artifact:write
  input_artifacts:
    - name: clean_dataset_path
      kind: dataset
      required: true
    - name: gtm_model_path
      kind: model
      required: false
  output_artifacts:
    - name: node_quality_table_path
      kind: analysis-table
      required: true
    - name: gtm_model_path
      kind: model
      required: false
    - name: zoomed_gtm_model_path
      kind: model
      required: false
    - name: zoomed_dataset_path
      kind: dataset
      required: false
  tags:
    - gtm
    - chemography
    - map-quality
    - trash-nodes
  keywords:
    - trash node
    - map quality
    - mixed node
    - crowded node
    - crowded region
    - zoom
    - zoomed map
    - hierarchical map
    - basis functions
    - map capacity
  required_tools:
    - chemspace_plan_analysis
    - gtm_load_and_prep_data
    - gtm_diagnose_trash_nodes
  optional_tools:
    - gtm_load_model_only
    - gtm_optimization
    - gtm_refit_with_capacity
    - gtm_zoom_nodes
    - gtm_sample_nodes
    - gtm_analyze_scaffolds_in_nodes
    - gtm_save_model_and_data
    - gtm_save_density_plot
    - report_save_rich
  example_prompts:
    - Check the current GTM map for trash nodes, explain why they formed, and fix what can be fixed.
---

# GTM Map Quality

Use this skill when a GTM map puts unrelated molecules into the same node ("trash nodes"), when nodes are too crowded to read, or when the user asks whether a map can be trusted, improved, or zoomed. To build or load a map, and for density or activity landscapes, use `gtm-density-landscape` and `gtm-activity-landscape`.

A trash node holds molecules that are no more similar to one another than a random bag drawn from the same dataset. A two-dimensional map of a high-dimensional descriptor space always has some: the aim is to find them, explain them, and reduce them where the evidence says a change helps, not to reach zero.

## Procedure

1. Call `chemspace_plan_analysis` with the `map_quality` intent and the dataset source. Ask any returned clarification questions before continuing.
2. Make sure a dataset is projected onto the map under review: load the map with `gtm_load_model_only` when needed, then call `gtm_load_and_prep_data`. Build a map first, following `gtm-density-landscape`, only when none exists.
3. Call `gtm_diagnose_trash_nodes`. Read `summary.fraction_in_trash_nodes`, `summary.trash_nodes`, `summary.crowded_nodes` and `summary.mean_off_manifold_ratio` first. When there are no trash nodes and no crowded node that matters to the request, say so and stop.
4. For each listed node, state a hypothesis and the evidence behind it, using `likely_causes`, `examples`, `top_scaffolds`, `alert_counts`, `off_manifold_fraction`, `mean_off_manifold_ratio`, `descriptor_norm_ratio`, `median_heavy_atoms` and `on_map_edge`. When the examples (one per scaffold) do not settle it, look further with `gtm_sample_nodes` or `gtm_analyze_scaffolds_in_nodes`.
5. Choose the remedy the hypothesis calls for (see Remedies). Tell the user what will change and what it costs before refitting a map of more than 5,000 molecules or replacing the session's current map.
6. Apply one change at a time and let the tool score it: `gtm_refit_with_capacity` for the whole map, `gtm_zoom_nodes` for one region.
7. Judge a change on its `heldout` scores only. Keep it when `improves_heldout` is true. Otherwise report that it did not help and leave the map as it was.
8. After a kept refit, call `gtm_diagnose_trash_nodes` again and compare it with the first diagnosis. Stop after three changes, or as soon as one fails to improve the held-out scores.
9. Persist a kept refit with `gtm_save_model_and_data`. `gtm_zoom_nodes` saves its own child map; plot it with `gtm_save_density_plot`, passing the returned `dataset_path` and `model_path`.
10. Report the before and after numbers side by side, what was changed, and which nodes are still trash and why.

## Remedies

| Evidence | What it means | What to do |
|---|---|---|
| `off_manifold_outliers`: most of the node sits far from it (`off_manifold_fraction` at or above 0.5), often on the map edge | The molecules lie outside what the map models and are parked in the nearest node | Report them as outside the map's domain. Do not tune the map for them. When they are not the subject of the study, propose a refit without them |
| `structure_alerts`: charged species, unusual elements, isotopes or extreme sizes are over-represented | Standardization left something unresolved, or the dataset mixes classes of chemistry | Follow `dataset-normalization`, correct or remove the records, then rebuild the map |
| `short_descriptor_vectors`: `descriptor_norm_ratio` well below 1 and, on count fingerprints, a low `median_heavy_atoms` | The molecules have few descriptor features, so they lie close together whatever their structure | Treat as unresolved chemotypes: add capacity or zoom the region. When small molecules matter to the study and the node stays mixed, propose another descriptor |
| `unresolved_chemotypes`: several scaffolds, low `top_scaffold_share`, `mean_off_manifold_ratio` near or below 1 | The molecules are close in descriptor space although their structures differ; the map's resolution or the descriptors do not separate them | Add capacity with `gtm_refit_with_capacity`. If held-out scores do not improve, zoom the region. If the zoomed map still mixes chemotypes, propose another descriptor |
| `crowding`: many times the average node population | One node carries more detail than it can show | `gtm_zoom_nodes` on the node, with `neighbor_radius=1` when its neighbours are crowded too |

## Expected Outputs

- Node-quality table (CSV) covering every populated node.
- Hypothesis and supporting evidence for each trash node discussed.
- Held-out comparison for every change that was tried, kept or not.
- Refitted GTM model, or zoomed child model and dataset, when a change was kept.

## Details

- **Capacity**: a larger `basis_functions_sqrt` or a smaller `reg_coeff` lets the manifold bend further, which is what separates chemotypes. More nodes (`nodes_sqrt`) add resolution without flexibility and rarely remove trash nodes on their own. A larger `basis_width` makes the manifold stiffer. With no hyperparameter given, `gtm_refit_with_capacity` grows the basis-function grid by half.
- **Zoom one region at a time**: a crowded node, with its neighbours when they are crowded too. Pooling every trash node of a map into one child map barely helps, because those molecules were never one region.
- **Entropy is blind to trash nodes**: `gtm_optimization` maximizes how evenly molecules spread over nodes, and an evenly filled map can still mix unrelated molecules. Do not accept or reject a capacity change on entropy.
- **Held-out scores decide**: a more flexible map always fits its own molecules better. `heldout_fraction_in_trash_nodes` and `heldout_similarity` are measured on molecules the map was not fitted on; quote those.
- **Changing the descriptor**: build the alternative map with `gtm_optimization(descriptor_type=...)`, prepare the same dataset on it, and diagnose it. For maps built from SMILES, `fraction_in_trash_nodes` and `within_node_similarity` are structural (Tanimoto on Morgan counts) whatever the map's descriptor, so the two diagnoses compare directly. Log-likelihoods of maps on different descriptors do not.
- **Default Map**: do not refit the pretrained Default Map unless the user asks to replace it with a map fitted on their own dataset. Zooming is always allowed: it adds a child map and leaves the current map in place.
- **Never edit GTM weights by hand**, and do not offer to. Node positions are not independent parameters: every node is a blend of the same few basis functions, so moving one node moves its neighbours. Weights come from the EM fit; change the data or the hyperparameters and refit.
- **Latent-space maps** (peptide latents): diagnosis works in the map's own descriptor space; capacity refits and zooms are not available for them.
