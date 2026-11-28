# Tools System

Deterministic Python functions and Agno `Toolkit` classes perform the scientific
work. Language models select tools and interpret results; they do not replace
descriptor calculation, database queries, GTM fitting, model inference, or
retrosynthetic search.

## Scientific toolkits

The main packages under `src/cs_copilot/tools/` are:

```text
tools/
├── databases/      ChEMBL REST and SQL backends
├── chemography/    GTM construction, projection, landscapes, and sampling
├── chemistry/      standardization, descriptors, similarity, design, retrosynthesis
├── analysis/       robustness result analysis
├── io/             DataFrame pointers, session memory, skills, and report export
└── constants.py    shared tool configuration
```

Toolkit classes register selected methods with Agno. Method names, signatures,
docstrings, and return values form part of the LLM-visible interface, so tool
methods should remain deterministic, validate inputs, and return explicit
artifact references where appropriate.

## MCP exposure

MCP reuses the scientific implementations through an additional contract
layer under `src/cs_copilot/mcp/`:

- tool specifications define public names, schemas, risk annotations, and
  profile membership;
- facades adapt session and workflow context to toolkit calls;
- the tool adapter enforces profile, task, timeout, idempotency, and artifact
  rules; and
- the server publishes only the selected capability profile.

A toolkit method is not automatically public through MCP. It must have an MCP
specification whose name starts with its group's prefix (`gtm_`, `chem_`, ...)
and belong to the selected profile. Role grants and profiles live in one
capability table, `src/cs_copilot/capabilities.py`: changing a role's groups
changes both the Agno specialist's allowlist and the MCP roles of every tool in
those groups, and every role must still fit inside its assigned profile.

## ChEMBL backends

`ChemblToolkit` supports REST, SQLite, PostgreSQL, and MySQL. With
`backend="auto"`, configured local databases are tried before REST and a
missing optional SQL driver falls through to the next candidate. REST requires
no local database configuration.

Local SQL deployments are useful for high-volume or offline queries. Database
connection settings are documented in the installation guide and `.env.example`.

## SynPlanner backend

The `SynPlannerToolkit` wrapper and the external SynPlanner/CGRtools stack are
installed with the default project dependencies. On first use, SynPlanner
downloads its runtime model and chemistry data when no local `synplan_data`
directory is available.

## The molecular latent engine

`AutoencoderToolkit` encodes SMILES to a latent vector and decodes latent
vectors back to molecules. chembed, a SELFIES transformer VAE
(`3BioCompBio/chembed-default`, 227 MB), is the engine behind it. It is supplied
as an `AutoencoderEngine` object, so the toolkit class, its nine registered Agno
tools and the `generation_engine="autoencoder"` provenance string do not name a
model. Build the toolkit through `make_autoencoder_toolkit()`.

**The deepchemography LSTM autoencoder was retired after v0.4.0.** It could not
encode SMILES longer than roughly 50 characters, which is most of the potent
chemotypes, and its 256-wide latent is unrelated to chembed's. Check out the
`v0.4.0` tag to reproduce results recorded on it. Names that selected it —
`AUTOENCODER_BACKEND=deepchemography`, the robustness `latent_engine` key, and
the `autoencoder`, `ae`, `latent` and `embedding` descriptor families — now
raise rather than silently running on chembed, so no result is attributed to a
model that did not produce it.

**`deepchemography` names a package and an engine, and they are not the same
thing.** The package ships two unrelated models: `LSTMAutoencoder`, the retired
small-molecule engine, and `peptides.PeptideWAE`, which backs peptide design and
has no chembed counterpart. Retiring the engine therefore did not retire the
dependency, and peptide generation keeps needing it.

### What chembed ignores

chembed decodes greedily. `temperature`, `decode_mode` and `max_length` are
accepted and have no effect, so **an agent must not offer a temperature or
sampling sweep when this engine is active** — `get_model_info()` reports
`supports_temperature` and `supports_stochastic_decode` as `False`. Diversity
comes only from latent noise (`noise_scale`, `latent_std`): a single encoded
molecule has a latent standard deviation near 0.72. Every generation audit
records the requested
settings alongside the applied ones, plus `ignored_parameters`, so no artifact
claims a setting that was never used.

Because diversity comes only from the noise, the scale matters. Measured over
aspirin, lidocaine and a large peptidomimetic, 60
samples each:

| `noise_scale` | aspirin | lidocaine | large seed |
|---|---|---|---|
| 0.1 | 0 distinct | 0 distinct | 1 distinct |
| 0.25 | 1, Tanimoto 0.55 | 6, Tanimoto 0.69 | 39, Tanimoto 0.52 |
| 0.5 | 23, Tanimoto 0.55 | 35, Tanimoto 0.50 | 60, Tanimoto 0.25 |
| 1.0 | 57, Tanimoto 0.30 | 60, Tanimoto 0.21 | 60, Tanimoto 0.17 |

At 0.1 the decoder simply returns the parent. chembed therefore defaults to
0.5, which yields analogues across the size range. Larger seeds drift further at
any given scale, so analogue work on big molecules wants 0.25. Omitting
`noise_scale` uses the engine's own default rather than a fixed number.

Sampling is also slower, because the decoder is autoregressive: 5000 molecules
take roughly 35 s on a GPU and about 17 minutes on CPU. `sample_molecules`
therefore defaults to 5000 on CUDA and 500 on CPU when no count is given, and
records which default it used.

### A manifold belongs to one latent space

The retired LSTM also emitted 256-wide latents, so a manifold fitted on it
accepts chembed vectors without error and returns meaningless coordinates. Such
manifolds survive in users' caches and in saved sessions, so two mechanisms stay:

- The descriptor families write different columns. chembed writes
  `chembed_embedding`, never the LSTM's `autoencoder_embedding`:
  `_compute_descriptors` reuses an existing descriptor column as a cache without
  recording which model wrote it.
- Manifolds carry a `descriptor_backend` tag, checked by
  `validate_gtm_descriptor_backend` before projection. One tagged `autoencoder`
  is refused; one published before the tag existed passes with a warning.

How little the shape tells you: encoding aspirin with both engines gave two
`(1, 256)` vectors whose cosine similarity is 0.13. Same size, otherwise
unrelated, so nothing but the tag and the column name can catch a swap.

The published manifold, `axelrolov/chemspacecopilot-gtm-chembed`
(`HUGGINGFACE_GTM_CHEMBED_REPO` / `_REVISION`, cached in
`~/.cache/cs_copilot/models/gtm-chembed`), is fitted on chembed latents of a
pinned 50,000-molecule frameset. It is pinned by revision rather than tracking a
branch, so a repository update cannot exchange it under results that depend on
it. `resolve_gtm_model_path` resolves the default map to it; a session that has
pinned its own map keeps that one. `scripts/refit_gtm_manifold.py` refits a
manifold, reusing the published hyperparameters rather than re-tuning them.

## Map quality: trash nodes, capacity and zoom

A GTM is a two-dimensional sheet bent through a descriptor space of a thousand
dimensions or more. It cannot keep every neighbourhood, so some nodes end up
holding molecules that have nothing to do with one another. Three `GTMToolkit`
tools find those nodes and give the manifold more room, and the
`gtm-map-quality` skill is the procedure that ties them together.

| Toolkit method | MCP tool | What it does |
|---|---|---|
| `diagnose_trash_nodes` | `gtm_diagnose_trash_nodes` | Flags trash and crowded nodes and reports what sits in them |
| `refit_gtm_with_capacity` | `gtm_refit_with_capacity` | Refits the map with more basis functions, or other hyperparameters, and scores the change on held-out molecules |
| `zoom_gtm_nodes` | `gtm_zoom_nodes` | Fits and saves a child map on the molecules of selected nodes |

The implementations live in `tools/chemography/gtm_map_quality.py`, which builds
on `gtm_operations.py`.

### What counts as a trash node

A populated node (five molecules or more) is a trash node when the mean pairwise
dissimilarity of its molecules is not below what random bags of the same size,
drawn from the same dataset, reach in all but 1% of draws. The reference is the
dataset itself, so a focused library and a diverse one are each judged on their
own scale.

Similarity is dot-product Tanimoto on Morgan counts whenever the map has SMILES,
whatever descriptor the map was fitted on. Maps built on Morgan fingerprints and
on chembed latents are therefore scored on one scale and can be compared. A map
without SMILES, such as a peptide latent map, is judged in its own descriptor
space.

Each flagged node carries the evidence needed to say why it formed:

| Evidence | Meaning |
|---|---|
| `off_manifold_fraction`, `mean_off_manifold_ratio` | How far the molecules sit from the node, in units of the model's noise. Far molecules are parked there because nothing else is closer |
| `descriptor_norm_ratio`, `median_heavy_atoms` | Short descriptor vectors, which for count fingerprints means small molecules, lie close together whatever they encode |
| `alert_counts`, `alert_fraction` | Net charge, unusual elements, isotopes, radicals, extra fragments, extreme sizes |
| `n_scaffolds`, `top_scaffold_share`, `top_scaffolds`, `examples` | What the node mostly holds, one example per scaffold |
| `likely_causes` | The explanations the numbers above support, in order |

### Who does what

The language model reads the evidence, states which explanation it supports,
chooses a remedy, and reads the held-out comparison the tool returns. It does
not touch the map: ChemographyKit's EM fits every weight.

Both remedies are scored on molecules the map was not fitted on. A more
flexible map always fits its own molecules better, so fit-set numbers cannot
decide anything. `refit_gtm_with_capacity` fits the current and the candidate
hyperparameters on the same 80% of the dataset and compares them on the other
20%; `zoom_gtm_nodes` does the same within the region. A refit replaces the
session's map only when the held-out scores improve (`keep="if_better"`). A
zoomed map never replaces anything: it is saved as its own model and dataset.

### What was measured

ChEMBL actives of eight targets (1,000 each; 6,400 fitted, 1,600 held out),
Morgan counts, and the hyperparameters `gtm_optimization` selects at its default
`low` strategy (22 x 22 nodes, 7 x 7 basis functions, width 0.5, regularization
100). One dataset and one split: read the direction, not the decimals.

| Map | Trash nodes | Held-out molecules in trash nodes | Held-out Tanimoto to node-mates | Entropy |
|---|---|---|---|---|
| As optimized (7 x 7 basis functions) | 31 | 9.1% | 0.660 | 0.923 |
| 10 x 10 basis functions | 19 | 6.3% | 0.676 | 0.902 |
| 14 x 14 basis functions | 18 | 5.0% | 0.690 | 0.896 |
| 22 x 22 basis functions | 10 | 4.0% | 0.699 | 0.886 |
| 14 x 14, regularization 1 | 13 | 3.9% | 0.694 | 0.891 |
| 14 x 14, width 1.0 | 22 | 7.0% | 0.682 | 0.906 |
| 30 x 30 nodes, 7 x 7 basis functions | 39 | 8.1% | 0.679 | 0.910 |

Three things follow, and the skill states them as rules:

- **Basis functions and regularization carry the effect.** More nodes with the
  same basis functions barely move it (9.1% to 8.1%).
- **Entropy points the other way.** Every map with fewer trash nodes has lower
  entropy than the one the entropy objective chose. Entropy rewards an evenly
  filled map, and an evenly filled map can still mix unrelated molecules.
- **Some trash remains.** The best map still sends about 4% of new molecules to
  trash nodes. The tools report the remainder; they do not promise zero.

Zooming was measured on the same map, again on held-out molecules of each
region (few molecules per region, so these are indications):

| Region | Molecules fitted / held out | Tanimoto to node-mates on the parent | On the child map |
|---|---|---|---|
| Trash node 19 | 76 / 15 | 0.41 | 0.68 |
| Trash node 41 | 50 / 13 | 0.37 | 0.63 |
| Trash node 33 | 47 / 11 | 0.24 | 0.57 |
| All 31 trash nodes pooled | 584 / 145 | 0.42 | 0.46 |

One crowded trash node resolves well in a child map. The leftovers of the whole
map pooled into one child map hardly do, because they were never one region:
zoom into regions, not into the list of everything that went wrong.

### Why weights are not edited directly

Moving a trash node by changing the weight matrix was tested on the same map and
is deliberately not offered. Every node is a blend of the same few basis
functions (50 weight rows for 484 nodes here), so nodes cannot be moved one at a
time.

To test it, each of the 31 trash nodes was given a target, the centroid of its
most common scaffold, and the weight matrix was changed by least squares to move
the nodes there, with and without a penalty on moving every other node.

| Map | Requested move achieved | Held-out molecules in trash nodes | Held-out log-likelihood | Neighbourhood preservation |
|---|---|---|---|---|
| EM fit, unedited | | 9.1% | -73.6 | 0.242 |
| Weights edited, other nodes left free | 96% | 18.9% | -493.5 | 0.047 |
| Weights edited, other nodes held in place (weight 0.1) | 28% | 7.8% | -94.6 | 0.228 |
| Weights edited, other nodes held in place (weight 1) | 10% | 8.6% | -75.0 | 0.240 |
| 22 x 22 basis functions, fitted by EM | | 4.0% | 35.1 | 0.291 |

Reaching the targets drags every other node about 580 times further than the
nodes being moved, and the map is destroyed. Holding the other nodes in place
leaves a quarter of the move and buys one percentage point with a worse fit
everywhere else. Adding basis functions and letting EM refit removes five
points and improves the fit. Change what EM is allowed to do; do not do its job
by hand.

### Limits

- Capacity refits and zoomed maps are available for maps built from SMILES
  descriptors. Latent-space maps are diagnosed only.
- On a map fitted on chembed latents the diagnosis computes Morgan fingerprints
  for the projected dataset once per loaded dataset, which takes minutes for
  tens of thousands of molecules.
- The causes are hints computed from fixed thresholds. They order the evidence;
  they do not replace looking at the molecules.

## Adding a tool

1. Implement or extend a toolkit in the appropriate scientific package and
   register only the methods intended for Agno.
2. Add the toolkit to the owning agent factory. A new toolkit class also joins
   its group in `src/cs_copilot/capabilities.py`, and a role that needs a new
   group gets it there.
3. If MCP should expose the operation, add its tool specification (named with
   its group's prefix), facade or adapter binding, and annotations. Roles and
   profiles are derived from the capability table; do not set them on the
   spec.
4. Update affected skills and workflow contracts when the operation changes a
   procedure, permission, or artifact contract.
5. Test deterministic behavior, role access, direct-tool/MCP parity, profile
   filtering, and artifact registration as applicable.
