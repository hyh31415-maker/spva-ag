# Public release boundary

## Included

- reusable SPVA-Ag source code;
- public configuration and the exact 56-predictor ordering;
- controlled synthetic contract benchmark;
- public HMAC canonicalization and test vectors;
- unit tests and release guards;
- aggregate manuscript tables and synthetic benchmark source data.

## Excluded

- raw or processed provider observations;
- private CLIVAR records or identifiers;
- row-level validation or locked-retrospective targets and predictions;
- training checkpoints, normalization arrays, and model weights;
- global monthly or three-dimensional NetCDF products;
- production HMAC keys, credentials, cookies, or private absolute paths.

The excluded material is not required to reproduce the controlled synthetic
mechanism experiment. Full real-data model reconstruction remains subject to
the original data-provider terms and access rights.

## Scientific interpretation

The synthetic benchmark demonstrates two controlled failure mechanisms:
evidence components crossing row-random roles and interpolation being treated
as dense evaluation truth. It does not quantify either bias in the real CDOM
archive.

The frozen model contract identifies the serving implementation and its
ordered inputs. Artifact hashes support auditability but do not distribute the
underlying artifacts.

The reported global execution demonstrates the reader, routing,
normalization, ensemble, chunking, masking, and output contract. It is not
independent validation of regional magnitude, deep gradients, temporal
homogeneity, uncertainty, or a seamless global product.
