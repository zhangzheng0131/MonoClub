# Data and code availability for submission

## Current manuscript wording

The manuscript currently states that data/evaluation artefacts and code are available from the first author upon reasonable request, subject to institutional approval. This wording is appropriate until a reviewed public repository and a stable URL/DOI exist.

## If this package is deposited publicly

After choosing a repository and a persistent DOI/URL, replace the manuscript statements with the following and insert the verified link:

> **Data availability.** The minimal synthetic demonstration data supporting the code example are available at [repository DOI/URL]. The full experimental video data and detailed annotations are not publicly redistributed because of third-party source, privacy, and institutional-use constraints; access may be considered by the corresponding author subject to the applicable permissions.

> **Code availability.** The minimal implementation of the joint inference procedure and the synthetic reproducibility example are available at [repository DOI/URL].

Do not claim that the public package reproduces the full experimental tables unless the exact versioned training code, checkpoints, data, splits, and evaluation protocol have also been legally cleared and deposited.

## Before public release

1. Obtain author/institution approval for the chosen code licence.
2. Audit every original video frame, annotation, model weight, and third-party dependency for licence, consent, and redistribution rights.
3. Remove local paths, account names, secrets, and any personally identifying metadata.
4. Add a release tag, commit hash, dependency lock file, and repository DOI.
5. Confirm that the README accurately distinguishes synthetic demo output from paper results.
