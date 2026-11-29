# Dataset Provenance and Licensing

## Dataset Identification

| Property | Value |
|---|---|
| Provider | PoolC |
| Distribution platform | Hugging Face |
| Repository | PoolC/1-fold-clone-detection-600k-5fold |
| Revision | c90e5302f9a4d306bacf278c08c043d5d7fa3e81 |
| Acquisition date | 2026-11-29 |
| Source partition | train |
| Reserved upstream partition | val |
| Acquired source records | 5,388,622 |
| Acquired Parquet shards | 9 |

## Primary Sources

- https://huggingface.co/datasets/PoolC/1-fold-clone-detection-600k-5fold
- https://huggingface.co/PoolC
- https://huggingface.co/datasets/PoolC/1-fold-clone-detection-600k-5fold/tree/main

## Provenance Assessment

The experimental dataset was acquired from the PoolC organization
through the Hugging Face platform.

The acquisition procedure recorded the repository identifier,
resolved revision, artifact sizes, SHA-256 fingerprints,
Parquet schemas, and row counts.

The acquired data consists of Python source-code pairs with
binary similarity labels and group identifiers.

The original authorship and licensing conditions of individual
source-code fragments have not been independently established.

## Licensing Assessment

Assessment date: 2026-11-29.

No explicit dataset license was identified in the publicly
visible repository metadata and file listing reviewed during
the Phase 4 documentation audit.

The public repository did not provide a complete dataset card
describing source-code provenance or usage restrictions.

The following conditions remain unverified:

- Permission to use the dataset for research.
- Permission to redistribute original source-code fragments.
- Permission to redistribute derived datasets.
- Permission to distribute trained model artifacts.
- Permission to exploit the dataset commercially.
- Licensing conditions of individual source-code fragments.

Public accessibility must not be interpreted as an unrestricted
license or a grant of redistribution rights.

## Data Handling Policy

Until applicable permissions have been established:

- Do not publish or redistribute the original dataset.
- Do not publish the derived Parquet datasets.
- Do not publish source-code samples from the human review audit.
- Keep research data outside the public Git repository.
- Retain methodological documentation and aggregate statistics.
- Review applicable permissions before proceeding with training
  and external distribution of resulting model artifacts.

## Scientific Interpretation

PoolC labels are treated as dataset-provided similarity annotations.

They are not interpreted as proof of plagiarism, unauthorized
copying, academic misconduct, or common authorship.

The limitations of the original annotation process and
source-code provenance constitute threats to construct validity.

## Data Availability Statement

The experimental source data was obtained from the PoolC
repository hosted on Hugging Face.

The acquisition revision and preprocessing configuration are
recorded to support reproducibility.

Original and derived source-code datasets are not redistributed
through the project repository.

Access to the upstream dataset remains subject to its applicable
terms and permissions.

## Outstanding Actions

- Obtain clarification of the dataset license from its maintainers.
- Identify the original dataset construction methodology.
- Identify relevant upstream source-code licenses.
- Establish research and redistribution permissions.
- Identify the original associated publication, if available.

## Assessment Status

Dataset identity: verified.

Artifact integrity: verified.

Underlying source-code provenance: incomplete.

Licensing and usage permissions: unresolved.
