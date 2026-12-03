"""Geometric and probabilistic template interpolation tools for HistFactory models.
"""

from ambientfisher.evermore_effects import (
    C2NormEffect,
    GeodesicMultiShapeModifier,
    GeodesicShapeEffect,
    TangentGPModifier,
    WassersteinMultiShapeModifier,
    WassersteinShapeEffect,
)
from ambientfisher.geodesic import (
    FrechetSimplexInterpolator,
    GeodesicMorpher,
    GeometryError,
    Systematic,
    fisher_speed,
    frechet_mean,
    geodesic_morph_jax,
    geodesic_morph_multi_jax,
    parallel_transport,
    slerp,
    sphere_exp,
    sphere_log,
    to_sphere,
)
from ambientfisher.gp_interpolators import (
    HellingerGPInterpolator,
    LogGPInterpolator,
    StandardGPInterpolator,
    TangentGPInterpolator,
)
from ambientfisher.interpolators import (
    AmbientFisherInterpolator,
    PoissonAFInterpolator,
)
from ambientfisher.likelihood import epistemic_poisson_nll
from ambientfisher.plot_style import PLOT_STYLE_PATH, use_plot_style
from ambientfisher.utils import direct_gnomonic
from ambientfisher.wasserstein import (
    WassersteinMorpher,
    wasserstein_morph_jax,
    wasserstein_morph_multi_jax,
)

__all__ = [
    "PLOT_STYLE_PATH",
    "AmbientFisherInterpolator",
    "C2NormEffect",
    "FrechetSimplexInterpolator",
    "GeodesicMorpher",
    "GeodesicMultiShapeModifier",
    "GeodesicShapeEffect",
    "GeometryError",
    "HellingerGPInterpolator",
    "LogGPInterpolator",
    "PoissonAFInterpolator",
    "StandardGPInterpolator",
    "Systematic",
    "TangentGPInterpolator",
    "TangentGPModifier",
    "WassersteinMorpher",
    "WassersteinMultiShapeModifier",
    "WassersteinShapeEffect",
    "direct_gnomonic",
    "epistemic_poisson_nll",
    "fisher_speed",
    "frechet_mean",
    "geodesic_morph_jax",
    "geodesic_morph_multi_jax",
    "parallel_transport",
    "slerp",
    "sphere_exp",
    "sphere_log",
    "to_sphere",
    "use_plot_style",
    "wasserstein_morph_jax",
    "wasserstein_morph_multi_jax",
]
