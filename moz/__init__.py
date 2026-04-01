"""
MOZ Solver Package

Modular architecture for Molecular Ornstein-Zernike solvers.
"""

# New modular components
from .closures import (
    ClosureRelation, 
    HNCClosure, 
    PYClosure, 
    MSAClosure, 
    KHClosure,
    RogersYoungClosure,
    MartynovSarkisovClosure,
    KhanpourClosure,
    ExtendedRogersYoungClosure,
    ZerahHansenClosure,
    SMSAClosure,
    VompeMartynovClosure,
    BomontBretonnetClosure,
    CharpentierJakseClosure,
    ChoudhuryGhoshClosure,
    DuhHaymetClosure,
    LeeClosure,
    ModifiedVerletClosure,
    VerletClosure,
    MHNCClosure,
    BallonePastoreGalliGazzillo,
    create_closure
)

from .strategies import (
    IterationStrategy,
    SimpleMixing,
    AndersonAcceleration,
    DIISAcceleration,
    AdaptiveMixing,
    NgAcceleration,
    create_strategy
)

from .solver_modular import MOZSolver

from .free_energy import compute_dG_solv

__all__ = [
    
    # Closures
    'ClosureRelation',
    'HNCClosure',
    'PYClosure',
    'MSAClosure',
    'KHClosure',
    'RogersYoungClosure',
    'MartynovSarkisovClosure',
    'KhanpourClosure',
    'ExtendedRogersYoungClosure',
    'ZerahHansenClosure',
    'SMSAClosure',
    'VompeMartynovClosure',
    'BomontBretonnetClosure',
    'CharpentierJakseClosure',
    'ChoudhuryGhoshClosure',
    'DuhHaymetClosure',
    'LeeClosure',
    'ModifiedVerletClosure',
    'VerletClosure',
    'MHNCClosure',
    'BallonePastoreGalliGazzillo',
    'create_closure',
    
    # Strategies
    'IterationStrategy',
    'SimpleMixing',
    'AndersonAcceleration',
    'DIISAcceleration',
    'AdaptiveMixing',
    'NgAcceleration',
    'create_strategy',
    
    # Solvers
    'MOZSolver',

    # Free energy
    'compute_dG_solv',
]
