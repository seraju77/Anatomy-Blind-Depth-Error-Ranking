"""anatomyblind: pixel-wise error ranking for a frozen monocular depth model in endoscopy."""
from .cues import CUE_NAMES, GEOMETRIC, STIMULUS, PHOTOMETRIC, local_cues, surface, shading, stimulus
from .heads import LocalHead, ContextHead, set_input_statistics, switch_off_constant_inputs, count_parameters
from .training import aligned_log_error, error_ranking_loss, pairwise_rank_loss, TRAINING
from .metrics import frame_metrics, paired_units, bootstrap_ci, holm

__version__ = "1.0.0"
