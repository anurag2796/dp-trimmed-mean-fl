# Contributing to DP Trimmed Mean FL

We welcome reports about reproducibility and corrections to the documentation, analysis, and evaluation tooling. Use the [issue chooser](https://github.com/anurag2796/dp-trimmed-mean-fl/issues/new/choose) to report a problem or propose a research extension. Search existing issues before opening a new one. Follow the [security policy](SECURITY.md) for vulnerabilities and the [code of conduct](CODE_OF_CONDUCT.md) when participating.

## Open a pull request

1. [Fork the repository on GitHub](https://github.com/anurag2796/dp-trimmed-mean-fl/fork) and clone your fork.
2. Create a branch from `main` in your clone.
3. Make one focused change and run the checks relevant to it.
4. Push your branch to your fork and open a pull request against `main` in this repository. Describe the change, link any related issue, and include the commands you ran and their results.

## Verify the artifact locally

Run these lightweight checks from the repository root with Python 3.12. They use the files in the repository and need no datasets or training.

```sh
python3 scripts/build_artifact_map.py --check
python3 paper/check_bibliography.py --offline
shasum -a 256 -c paper/CHECKSUMS.sha256
```

To check the archived Table 3 values and the lower-trim sweep, create a Python 3.12 virtual environment and install NumPy and SciPy.

```sh
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install 'numpy>=1.26' 'scipy>=1.14'
python verification/check_table3.py
python verification/check_beta_sweep.py --check
```

For the complete verification pipeline and PDF compilation, use the [reproduction instructions](README.md#3-reproduce-the-paper) and [environment reference](Dockerfile.reproduce). In a reproducibility report, include the commit or tag, operating system, Python and dependency versions, exact command, and the expected and observed output.

## Preserve the published evidence

Use the [artifact map](ARTIFACT.md) to locate the records, study protocols, generators, and plots for the claim your change affects. Keep the archived data in `results/`, checked-in generated paper artifacts, and `paper/CHECKSUMS.sha256` intact for routine changes. For a proposed correction that affects those files, open an issue with the claim and supporting evidence first. Keep outputs from fresh experiments separately and label them with the run configuration and revision.

## Licensing

The repository has no repository-wide license declaration. Vendored code retains its own terms, including the [FedML license](third_party/fedml_03e11dfe/LICENSE).
