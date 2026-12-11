# Changelog

## [0.4.2](https://github.com/msinclair-py/rust-simulation-tools/compare/v0.4.1...v0.4.2) (2026-12-11)


### Bug Fixes

* **ipsae:** handle Result from ZipFile::name in zip 9 ([9bfa727](https://github.com/msinclair-py/rust-simulation-tools/commit/9bfa727d1c6914ee919f9889a5faf219cd1abfe0))

## [0.4.1](https://github.com/msinclair-py/rust-simulation-tools/compare/v0.4.0...v0.4.1) (2026-12-10)


### Features

* **ipsae:** implement directional ipSAE2 scoring and predictor parsers ([#93](https://github.com/msinclair-py/rust-simulation-tools/issues/93)) ([bfda3ff](https://github.com/msinclair-py/rust-simulation-tools/commit/bfda3fff45293f8e543a41b08d33d5494818119e))


### Performance Improvements

* **minimize:** use Strong Wolfe cubic-interpolation line search in CG ([#94](https://github.com/msinclair-py/rust-simulation-tools/issues/94)) ([91a8d05](https://github.com/msinclair-py/rust-simulation-tools/commit/91a8d05b98d2a052b1aa83edf68f172ffa35a956))


### Documentation

* **skills:** update skills for current API and add rst-fingerprint ([#95](https://github.com/msinclair-py/rust-simulation-tools/issues/95)) ([8f21e8c](https://github.com/msinclair-py/rust-simulation-tools/commit/8f21e8c24b56237a228b1885137df515277839c6))


### Miscellaneous Chores

* release 0.4.1 ([83e68d3](https://github.com/msinclair-py/rust-simulation-tools/commit/83e68d3634fa360e73200a998f9b3d35cc78bbdd))

## [0.4.0](https://github.com/msinclair-py/rust-simulation-tools/compare/v0.3.0...v0.4.0) (2026-12-08)


### Features

* centralize residue classification and move ipSAE onto core structure parsers ([#62](https://github.com/msinclair-py/rust-simulation-tools/issues/62)) ([#70](https://github.com/msinclair-py/rust-simulation-tools/issues/70)) ([f6351de](https://github.com/msinclair-py/rust-simulation-tools/commit/f6351def1a010dfd4c07a702949dc467c45b74e3))
* connect Antechamber directly to SystemBuilder and unify element perception ([#67](https://github.com/msinclair-py/rust-simulation-tools/issues/67)) ([#73](https://github.com/msinclair-py/rust-simulation-tools/issues/73)) ([411a486](https://github.com/msinclair-py/rust-simulation-tools/commit/411a486125951cba8e3fcf6127e9a7028bede20a))
* consolidate trajectory streaming, FrameRange seeking, and Fragment unwrapping ([#61](https://github.com/msinclair-py/rust-simulation-tools/issues/61)) ([#69](https://github.com/msinclair-py/rust-simulation-tools/issues/69)) ([1b7f52b](https://github.com/msinclair-py/rust-simulation-tools/commit/1b7f52b82a90b36f39c71e5d1942f2afca311a6a))
* deepen fingerprints, Inpcrd/minimization, and MM-PBSA BindingModel ([#71](https://github.com/msinclair-py/rust-simulation-tools/issues/71)) ([f87bd18](https://github.com/msinclair-py/rust-simulation-tools/commit/f87bd18aae8a28858f6a58e808a58e46ad05e769))
* public documentation site, PEP 561 type stubs, and Rustdoc publishing ([#91](https://github.com/msinclair-py/rust-simulation-tools/issues/91)) ([693a022](https://github.com/msinclair-py/rust-simulation-tools/commit/693a02250385b0fe493e6fe52328dc7e471d205f))
* **tleap:** unify PDB/mmCIF polymer loading, stateful salt placement, and in-memory parameterization ([#66](https://github.com/msinclair-py/rust-simulation-tools/issues/66)) ([#72](https://github.com/msinclair-py/rust-simulation-tools/issues/72)) ([e2bce67](https://github.com/msinclair-py/rust-simulation-tools/commit/e2bce6758545600ca8b01b71e3902928b6270b99))
* unify Subset selection for VMD type queries and minimization restraints ([#60](https://github.com/msinclair-py/rust-simulation-tools/issues/60)) ([#68](https://github.com/msinclair-py/rust-simulation-tools/issues/68)) ([60c5dbc](https://github.com/msinclair-py/rust-simulation-tools/commit/60c5dbcd567e110f102ffface5af6822d3019273))


### Documentation

* add Inpcrd and sharpen Subset selection in GLOSSARY.md ([9cfa9b1](https://github.com/msinclair-py/rust-simulation-tools/commit/9cfa9b185dfe7e77f2e2f55126eca9e79e4790c9))

## [0.3.0](https://github.com/msinclair-py/rust-simulation-tools/compare/v0.2.5...v0.3.0) (2026-12-05)


### Documentation

* refresh README for Python workflows and Rust workspace ([#58](https://github.com/msinclair-py/rust-simulation-tools/issues/58)) ([4c7796c](https://github.com/msinclair-py/rust-simulation-tools/commit/4c7796c93ec725ecd22c2666f8b52d348b7e7767))


### Miscellaneous Chores

* configure dependabot and release-please ([6d10e06](https://github.com/msinclair-py/rust-simulation-tools/commit/6d10e068e9038483cbe13949b95026725462b6d4))
