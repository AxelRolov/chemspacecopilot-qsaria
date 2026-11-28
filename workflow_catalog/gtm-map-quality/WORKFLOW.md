---
name: gtm-map-quality
description: Find trash nodes on a GTM map, explain them from evidence, and relieve them with a capacity refit or a zoomed child map scored on held-out molecules.
metadata:
  title: GTM map quality
  status: stable
  version: 2.0.0
  depends_on: []
  profiles:
    - gtm-analysis
  permissions:
    - network:read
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
  preflight_tools:
    - chemspace_plan_analysis
  required_tools:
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
  recommended_prompt: gtm_agent
---

# GTM Map Quality

Use this workflow to check a GTM map for trash nodes and crowded regions, explain them, and reduce them where a measured change helps.

1. Run `chemspace_plan_analysis` with the `map_quality` intent and the dataset source.
2. Project the dataset onto the map under review with `gtm_load_model_only` / `gtm_load_and_prep_data`; build a map with `gtm_optimization` only when none exists.
3. Run `gtm_diagnose_trash_nodes` and read the whole-map summary before the per-node evidence.
4. State a hypothesis per trash node from its evidence; inspect further with `gtm_sample_nodes` or `gtm_analyze_scaffolds_in_nodes` when needed.
5. Apply one remedy at a time: `gtm_refit_with_capacity` for the whole map, `gtm_zoom_nodes` for one region.
6. Keep a change only when its held-out scores improve, then re-run `gtm_diagnose_trash_nodes`.
7. Persist a kept refit with `gtm_save_model_and_data`; plot a zoomed map with `gtm_save_density_plot` from its returned paths.
8. Save before/after numbers and remaining trash nodes with `report_save_rich` when a report artifact is requested.
