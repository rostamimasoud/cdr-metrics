cdr-metrics
===========

Authors: Yu Li, Masoud Rostami, Dandan Fan, Yajing Yuan, Bijan Fallah and Li-Yun Fu.

Codes for "Offsetting agricultural methane and nitrous oxide with
temporary carbon removal, regardless of the climate metric": the AR6-consistent
impulse-response
model, the compensation-ratio atlas and its factorisation into gas and storage
factors, least-cost portfolios under three climate metrics, the cost of metric
ambiguity, deployment timing, multi-basket rules, guaranteed neutrality under
uncertainty, and the New Zealand crediting-error case. The scripts produce every
number, Figs. 1-13, Supplementary Figs. 1-26 and Supplementary Tables 1-14.

No intermediate results are included; every stage writes its own results.


Dependency on the upstream model
--------------------------------
The code builds on the closed-form climate-and-portfolio package `cipo` and its
plotting and scenario scripts (scripts/common.py, scripts/scenarios.py), which
are not included. Point CIPO_UPSTREAM at the root of that repository (the folder
holding cipo/ and scripts/):

    export CIPO_UPSTREAM=/path/to/cipo-repository

Without it, analysis/py.sh looks for WP1/upstream in the repository root. The
results were produced with upstream commit 7c8f36e; the upstream files are only
imported, never modified.


Environment
-----------
Python 3.12 with the versions used for the paper (requirements.txt):

    pip install -r requirements.txt

Two upstream scripts rerun in stage WP01 need older libraries, installed into
separate folders and selected by analysis/py.sh:

    pip install --target <dir_plot>  matplotlib==3.9.4   # RPWORK_PLOT_SITE=<dir_plot>
    pip install --target <dir_table> pandas==2.2.3       # RPWORK_TABLE_SITE=<dir_table>

Every script is run through the wrapper, from the repository root, in bash
(Git Bash on Windows):

    bash analysis/py.sh <script.py> [args]      # PYTHON=<interpreter> to override


Running the analysis
--------------------
Stages must run in the order below (not in numerical order: WP07 reads results
of WP09); there is no stage WP11. Each stage writes results/ and figures/ inside
its own folder, which later stages read.

    mkdir -p model_correction/results
    bash analysis/py.sh model_correction/code/validate_metrics.py      # tier-1 check of the model
    bash analysis/py.sh model_correction/code/rerun_baseline.py        # corrected vs original model
    bash analysis/py.sh model_correction/code/metric_attainability.py  # input of WP05
    bash analysis/WP01_corrected_baseline/run_wp1.sh         # baseline rerun, corrected model
    bash analysis/WP02_multigas_atlas/run_wp2.sh             # compensation-ratio atlas
    bash analysis/WP03_translation_layer/run_wp3.sh          # translation to GWP/GTP units
    bash analysis/WP04_crediting_error/run_wp4.sh            # crediting rules, New Zealand
    bash analysis/WP05_metrics_attainability/run_wp5.sh      # attainability within capacity
    bash analysis/WP06_optimal_robust_portfolios/run_wp6.sh  # metric-specific, robust portfolios
    bash analysis/WP08_multibasket_rules/run_wp8.sh          # multi-basket, two-basket rules
    bash analysis/WP09_timing_path_constraints/run_wp9.sh    # timing, reversals, Pareto, blends
    bash analysis/WP07_noregret_fixed_mixes/run_wp7.sh       # no-regret measures, fixed mixes
    bash analysis/WP10_uncertainty_confidence/run_wp10.sh    # uncertainty, guaranteed neutrality
    bash analysis/WP12_application_robustness/run_wp12.sh    # robustness, validation tiers

Paper figures and tables (after all stages):

    bash analysis/py.sh paper/figures/make_fig_framework.py     # Fig. 1
    bash analysis/py.sh paper/figures/make_main_figures.py      # Figs. 2, 3, 5, 7
    bash analysis/py.sh paper/figures/make_fig_networming.py    # Fig. 4
    bash analysis/py.sh paper/figures/make_fig_nz.py            # Fig. 11 (map, pathways)
    bash analysis/py.sh paper/figures/make_fig_atlas3d.py       # Supplementary Fig. 3
    bash analysis/py.sh paper/manuscript/make_figures.py        # numbered PDF + PNG sets
    bash analysis/py.sh paper/manuscript/make_si_tables.py      # si_tables.tex

The other figures are drawn by the figures.py step of their stage (Figs. 6, 8-10,
12, 13 and the remaining Supplementary Figs.). make_figures.py lists the source
of every numbered figure and writes paper/manuscript_LaTeX/figures/ and
paper/manuscript_LaTeX/si_figures/ (vector PDF, plus PNG at 1,200 dpi for line
art and 600 dpi for figures with rasterised fills); make_si_tables.py writes
paper/manuscript_LaTeX/si_tables.tex.

Unit tests:

    bash analysis/py.sh -m pytest analysis/tests -q

Stage WP01 also runs the upstream test suite against the corrected model. A few
upstream tests fail by design (3 with non-fossil methane, 1 with gas-only),
because they assert values of the uncorrected model.


Layout
------
    analysis/rpwork/          model package: climate.py (AR6-consistent response),
                              gases.py (247 gases of AR6 Table 7.SM.7), models.py
                              (pathway, stores, costs, caps), metrics.py,
                              translation.py, solvers.py, dynamic_metric.py,
                              crediting.py, perturb.py, fastint.py, env.py, repro.py
    analysis/tests/           unit tests
    analysis/WPnn_*/          analysis stages listed above
    analysis/reference_data/  input data (below)
    model_correction/code/    AR6-consistent model correction and its checks
    model_correction/reference_data/   AR6 response functions used by the checks
    paper/figures/            figure composition scripts and map_data/
    paper/manuscript/         assembly of the figure sets and SI tables


Data
----
Each data folder under analysis/reference_data/ has a MANIFEST.json with the
source URL and SHA-256 of every file.

    analysis/reference_data/IPCC_Ch7/
        AR6 WGI Chapter 7 gas parameters and metric tables. The official
        generation code (.py, notebook) is not included;
        analysis/WP02_multigas_atlas/fetch_ipcc_ch7.py downloads and verifies it.
    analysis/reference_data/NZ/downloads/
        New Zealand Greenhouse Gas Inventory 1990-2024 and Emissions Projections
        (January 2026), Ministry for the Environment.
    analysis/reference_data/NZ/regional_emissions/
        Stats NZ regional greenhouse-gas accounts 2024 (CC BY 4.0).
    analysis/reference_data/SSP/downloads/
        Manifest only. The harmonised CMIP6 SSP emissions (Gidden et al. 2019)
        and the model-region mapping are downloaded from the IIASA SSP database
        (free registration, no redistribution); place SSP_CMIP6_201811.csv.zip
        and cmip6_iam_model_region_mapping.xlsx here.
    paper/figures/map_data/
        Natural Earth coastlines, regions and cities (public domain), as
        GeoJSON; the country file keeps the geometry and the English names.


License
-------
MIT License, see LICENSE.
