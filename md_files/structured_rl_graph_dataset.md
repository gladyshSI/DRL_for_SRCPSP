# Approved precedence graphs and split manifests

Updated: 2026-10-26 (documentation only; no checks rerun). [Start here](SRL_READMY.md).

The graph-dataset step is implemented in `rl/graph_dataset.py`. It loads existing
precedence only from these project-relative folders:

- `data/occidata/graphs/parsedPSPLib`
- `data/occidata/graphs/FasterGeneratedGraphs/200_notDummyVertices-80`
- `data/occidata/graphs/FasterGeneratedGraphs/400_notDummyVertices-80`

No input graphs are generated, repaired, or overwritten. Hidden duration laws,
calibration observations, worker configurations, and scenarios are attached by
the implemented instance layer; see [structured_rl_instances.md](structured_rl_instances.md).

## Run directly in PyCharm

Run `srl/prepare_srl_graph_dataset.py`, or call its function:

```python
from srl.prepare_srl_graph_dataset import main

manifest = main(
    seed=20261019,
    output_path="data/structured_rl/graph_manifest.json",
)
```

Relative paths resolve from the project root, independently of PyCharm's working
directory. The function prints counts/strata, saves JSON, and returns the
manifest. An identical existing manifest is left untouched. Different existing
contents raise `FileExistsError`; choose a new output path for a different seed
or changed source inventory. Outputs cannot be placed in the original graph
directory or outside the project. No command-line arguments are needed.

## Parsing and precedence preservation

The inventory reads files directly inside the three folders. Non-TXT files and
invalid graphs are recorded as excluded with reasons. Missing source folders
cause an explicit failure; there is no fallback dataset or random graph source.
Source paths and resolved symlink targets must both satisfy the allowlist.

The parser accepts adjacency rows, whitespace, optional trailing commas, blank
lines, an optional sink row, and a UTF-8 BOM. It infers vertices from row IDs and
destinations instead of trusting the filename. Duplicate occurrences of an edge
represent the same precedence constraint. Malformed identifiers, self-loops,
cycles, fewer than two vertices, or multiple sources/sinks are rejected.

Dense IDs are required by the scheduling code. The single source maps to zero,
the sink to `n_jobs-1`, and remaining IDs are sorted before mapping. The full
original-to-normalized mapping is saved. Every imported edge is preserved under
that one-to-one mapping; no source/sink connections or precedence edges are added.
`PrecedenceSpec.to_graph()` returns an independent legacy `PrecedenceGraph`.

## Duplicate groups and deterministic splits

SHA-256 content hashes identify exact input bytes. A separate fingerprint hashes
the job count and sorted normalized directed-edge list. It ignores adjacency-row
order, successor ordering, line endings, redundant edge occurrences, and
monotonic/gapped ID changes handled by normalization. This is **not** a general
graph-isomorphism canonicalizer for arbitrary permutations of productive IDs;
the fingerprint scheme is versioned explicitly.

Files with the same graph fingerprint form one group, even across folders. The
lexicographically first relative path is the representative. Its source folder
and parsed job count define the group's stratum, so duplicate aliases do not
inflate quotas. Every alias receives the same split as its representative.

The train/validation/test weights are **10:2:3**, equivalent to 600:120:180. Each
stratum uses its own local seeded RNG and largest-remainder rounding; ties use
train, validation, test order. For 80 unique graphs this produces 53/11/16.
Very small strata can have empty splits; actual counts are always recorded.
No global random state is modified, and timestamps are omitted for reproducible
manifest contents.

Split before attaching duration, worker, calibration, or scenario variants.
Every such variant must inherit its base graph's split. These splits protect
SRL training/validation/test isolation; they do not prove absence of overlap
with historical COAML pretraining, whose manifest is unavailable.

## Manifest and loading APIs

The manifest contains schema/fingerprint/split versions, seed and source
allowlist, summary counts, source-size strata, unique graph groups, and every
discovered file record. Records include original and resolved relative paths,
source folder, raw content hash, graph fingerprint, parsed job/edge counts,
node mapping, status/split, duplicate representative, or exclusion reason.
Unreadable or denied files can have a null hash because they were not read.

`accepted_files` counts all valid files, including duplicates. `unique_graphs`
counts usable base graphs; `duplicate_files` counts extra aliases. `split_counts`
counts unique groups, while `file_split_counts` includes duplicate aliases.

```python
from rl.graph_dataset import load_manifest_graph

training_records = [
    record for record in manifest["records"]
    if record["status"] == "accepted" and record["split"] == "train"
]
spec = load_manifest_graph(training_records[0])
graph = spec.to_graph()
```

Reloading verifies allowlisted provenance, content hash, and graph metadata;
changed source files are rejected. Use representatives to avoid accidental
oversampling of duplicate graphs.

Other APIs are `parse_precedence_graph(text)`, `load_precedence_graph(path)`,
`build_graph_manifest(seed)`, and `save_graph_manifest(manifest, output_path)`.
Optional `project_root` arguments support relocated projects and isolated test
fixtures without changing the approved relative directory list.

## Saved inventory, historical verification, and remaining work

The actual 2026-10-19 run accepted all **1720** source files, with no exclusions
and no repeated normalized-edge fingerprints. The saved manifest is
`data/structured_rl/graph_manifest.json`, seed 20261019:

| Source / job count | Unique graphs | Train | Validation | Test |
|---|---:|---:|---:|---:|
| parsedPSPLib / 32 | 480 | 320 | 64 | 96 |
| parsedPSPLib / 62 | 480 | 320 | 64 | 96 |
| parsedPSPLib / 122 | 600 | 400 | 80 | 120 |
| FasterGeneratedGraphs / 202 | 80 | 53 | 11 | 16 |
| FasterGeneratedGraphs / 402 | 80 | 53 | 11 | 16 |
| Total | 1720 | 1146 | 230 | 344 |

The recorded second complete scan reproduced the saved contents, including source hashes;
the second save was a no-op. At that milestone the focused suite ran 68 methods: 66 passed,
CUDA and Windows symlink-creation checks skipped.

Focused tests are in `tests/test_srl_graph_dataset.py`. They cover source
allowlisting, reversible ID normalization, precedence preservation, duplicate
groups across folders, deterministic source/size splits and rounding, exclusion
reasons, manifest serialization, changed-file detection, no overwrite, and the
actual repository collections. The symlink test skips where Windows does not
permit creating symlinks.

Nominal/worker assignment, hidden normal-plus-exponential sampling, and
independent empirical calibration are now implemented separately and prepared
for all 1720 graphs; see `structured_rl_instances.md`. At the later actor-learning
milestone, the recorded suite had 242 passes and six skips (five CUDA cases and
Windows symlink creation). The v2 instances use zero-duration source/sink and
workers `{32:4, 62:5, 122:8, 202:12, 402:15}` without altering graph splits.
Independent hidden-law evaluation/rewards are implemented separately, preserving
the finite-support reference and accepting execution beyond calibration extrema.
Graph loading does not implement SRL training or alter legacy scheduling modules.
The trainer, full resume, paired comparison runner, and cluster launchers are
implemented separately. Current pilot/study configs reuse these saved splits;
cluster verification, production experiments, and distribution controls remain.
All further Markdown documentation belongs in `md_files/`.
