"""Paper-only numerical baselines; no labels, models, or generation are loaded."""

from .adaptations import (
    ResponseCandidate, aggregate_step_scores, mean_valid,
    score_final_response_set, score_step_response_set,
)
from .graph import cocoa_score, eigv_score, kle_heat_score
from .multistep import (
    aggregate_step_uncertainties, build_tdp_baseline_step_scores,
    compute_multitdp_baseline, compute_tdp_baseline,
    compute_stepwise_deg, compute_stepwise_ls, compute_stepwise_pe,
    compute_stepwise_ppl, compute_stepwise_sd, compute_stepwise_se,
    compute_stepwise_sentsar,
)
from .native_final import score_native_final_response_set
from .records import TDPStepRecord, TrajectoryDependentDecisionProcess
from .saup import RobertaSquadSemanticDistance, compute_saup_diagnostics
from .sgd import compute_sgd_sp, compute_sgd_sp_diagnostics
from .snne import RougeLSimilarity, compute_snne, compute_snne_diagnostics
from .uprop import compute_tdp_uprop, compute_tdp_uprop_diagnostics, compute_uprop

PAPER_BASELINE_FAMILIES = (
    'SNNE', 'EigV', 'CoCoA-MaxProb', 'CoCoA-PPL', 'KLE', 'PE', 'SentSAR',
    'Degree', 'SE', 'SD', 'LS', 'PPL', 'SGD', 'UProp', 'SAUP',
)
PAPER_FINAL_METHODS = tuple(f'{name}-Final' for name in PAPER_BASELINE_FAMILIES[:13])
PAPER_STEPAGG_METHODS = tuple(f'{name}-StepAgg' for name in PAPER_BASELINE_FAMILIES[:13])
