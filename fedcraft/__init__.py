"""FedCRAFT: Certified Debiased Relational Alignment via Coordinate-Free Fused Optimal Transport."""

from .dp_release import (
    analytic_gdp_mu,
    record_local_sphere_normalize,
    dp_source_release,
    debias_and_project_edm,
    compute_dp_geometry_bound,
)
from .cf_fgw import (
    compute_multiscale_geometry,
    compute_coordinate_free_invariants,
    solve_cf_fgw_multistart,
    compute_stability_certificate,
)
from .metrics import (
    evaluate_predictions,
    compute_ece,
    compute_selective_metrics,
    paired_statistical_tests,
)
