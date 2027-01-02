from __future__ import annotations

import gc
import tracemalloc

import numpy as np
import pandas as pd
import pytest
from scipy.stats import norm

from skfolio.distribution import (
    ClaytonCopula,
    CopulaRotation,
    DependenceMethod,
    Gaussian,
    GaussianCopula,
    GumbelCopula,
    IndependentCopula,
    StudentTCopula,
    VineCopula,
)
from skfolio.distribution.multivariate._utils import RootNode


@pytest.fixture
def expected_marginals():
    return [
        {
            "name": "JohnsonSU",
            "params": {
                "scale_": 0.01506,
                "loc_": 0.00158,
                "a_": 0.02993,
                "b_": 1.19399,
            },
        },
        {
            "name": "JohnsonSU",
            "params": {
                "scale_": 0.03051,
                "loc_": -0.00159,
                "a_": -0.09574,
                "b_": 1.21257,
            },
        },
        {
            "name": "StudentT",
            "params": {"scale_": 0.01284, "loc_": 0.00054, "dof_": 3.32409},
        },
        {
            "name": "StudentT",
            "params": {"scale_": 0.01529, "loc_": 0.00149, "dof_": 3.2509},
        },
        {
            "name": "JohnsonSU",
            "params": {
                "scale_": 0.01302,
                "loc_": 0.00028,
                "a_": -0.01353,
                "b_": 1.11684,
            },
        },
        {
            "name": "JohnsonSU",
            "params": {
                "scale_": 0.01265,
                "loc_": -0.00108,
                "a_": -0.04587,
                "b_": 0.98439,
            },
        },
        {
            "name": "StudentT",
            "params": {"scale_": 0.00942, "loc_": 0.00119, "dof_": 3.1672},
        },
        {
            "name": "StudentT",
            "params": {"scale_": 0.00722, "loc_": 0.00062, "dof_": 3.21906},
        },
        {
            "name": "StudentT",
            "params": {"scale_": 0.01055, "loc_": 0.00053, "dof_": 3.01599},
        },
        {
            "name": "StudentT",
            "params": {"scale_": 0.00685, "loc_": 0.00074, "dof_": 2.88268},
        },
        {
            "name": "StudentT",
            "params": {"scale_": 0.01011, "loc_": 0.00084, "dof_": 3.0279},
        },
        {
            "name": "StudentT",
            "params": {"scale_": 0.00894, "loc_": 0.00055, "dof_": 3.37539},
        },
        {
            "name": "JohnsonSU",
            "params": {
                "scale_": 0.01307,
                "loc_": 0.00121,
                "a_": 0.01063,
                "b_": 1.15195,
            },
        },
        {
            "name": "StudentT",
            "params": {"scale_": 0.00709, "loc_": 0.00071, "dof_": 3.23259},
        },
        {
            "name": "JohnsonSU",
            "params": {
                "scale_": 0.01127,
                "loc_": -0.00031,
                "a_": -0.05647,
                "b_": 1.17291,
            },
        },
        {
            "name": "StudentT",
            "params": {"scale_": 0.0071, "loc_": 0.0006, "dof_": 3.09206},
        },
        {
            "name": "JohnsonSU",
            "params": {
                "scale_": 0.04371,
                "loc_": -0.00742,
                "a_": -0.20311,
                "b_": 1.47876,
            },
        },
        {
            "name": "StudentT",
            "params": {"scale_": 0.01012, "loc_": 0.00093, "dof_": 3.15962},
        },
        {
            "name": "StudentT",
            "params": {"scale_": 0.00784, "loc_": 0.00052, "dof_": 3.03197},
        },
        {
            "name": "JohnsonSU",
            "params": {
                "scale_": 0.01273,
                "loc_": -0.0002,
                "a_": -0.0341,
                "b_": 1.11558,
            },
        },
    ]


@pytest.fixture
def expected_trees():
    return [
        [
            (0, 12, set(), "StudentTCopula", (0.658, 2.677)),
            (1, 12, set(), "GumbelCopula", (1.471, CopulaRotation.R180)),
            (2, 8, set(), "StudentTCopula", (0.898, 3.068)),
            (3, 6, set(), "StudentTCopula", (0.553, 4.8)),
            (4, 8, set(), "StudentTCopula", (0.546, 4.011)),
            (4, 19, set(), "StudentTCopula", (0.853, 3.463)),
            (5, 8, set(), "StudentTCopula", (0.557, 3.463)),
            (6, 8, set(), "StudentTCopula", (0.457, 3.714)),
            (6, 12, set(), "StudentTCopula", (0.509, 3.833)),
            (6, 18, set(), "StudentTCopula", (0.454, 3.78)),
            (7, 11, set(), "StudentTCopula", (0.577, 4.002)),
            (7, 15, set(), "StudentTCopula", (0.517, 3.898)),
            (7, 17, set(), "StudentTCopula", (0.48, 3.838)),
            (9, 13, set(), "StudentTCopula", (0.745, 3.431)),
            (10, 14, set(), "StudentTCopula", (0.553, 3.791)),
            (11, 14, set(), "StudentTCopula", (0.598, 4.852)),
            (13, 15, set(), "StudentTCopula", (0.675, 3.75)),
            (15, 18, set(), "StudentTCopula", (0.472, 4.93)),
            (16, 19, set(), "StudentTCopula", (0.495, 5.371)),
        ],
        [
            (0, 1, {12}, "StudentTCopula", (0.215, 12.542)),
            (0, 6, {12}, "StudentTCopula", (0.181, 18.598)),
            (2, 5, {8}, "GaussianCopula", 0.109),
            (3, 8, {6}, "StudentTCopula", (0.26, 11.079)),
            (8, 19, {4}, "StudentTCopula", (0.196, 9.264)),
            (4, 5, {8}, "StudentTCopula", (0.27, 11.093)),
            (4, 6, {8}, "StudentTCopula", (0.113, 7.479)),
            (4, 16, {19}, "StudentTCopula", (0.153, 16.45)),
            (8, 12, {6}, "StudentTCopula", (0.275, 4.443)),
            (12, 18, {6}, "StudentTCopula", (0.165, 8.678)),
            (6, 15, {18}, "StudentTCopula", (0.264, 6.968)),
            (11, 17, {7}, "StudentTCopula", (0.215, 7.467)),
            (7, 14, {11}, "StudentTCopula", (0.325, 7.324)),
            (15, 17, {7}, "StudentTCopula", (0.176, 11.657)),
            (7, 13, {15}, "StudentTCopula", (0.276, 8.221)),
            (9, 15, {13}, "StudentTCopula", (0.286, 7.061)),
            (10, 11, {14}, "StudentTCopula", (0.35, 10.278)),
            (13, 18, {15}, "StudentTCopula", (0.238, 10.944)),
        ],
        [
            (1, 6, {0, 12}, "GaussianCopula", 0.085),
            (0, 8, {12, 6}, "GumbelCopula", (1.115, CopulaRotation.R180)),
            (2, 4, {8, 5}, "StudentTCopula", (0.067, 13.277)),
            (3, 4, {8, 6}, "StudentTCopula", (0.083, 21.881)),
            (19, 5, {8, 4}, "StudentTCopula", (0.138, 15.661)),
            (8, 16, {19, 4}, "IndependentCopula", None),
            (5, 6, {8, 4}, "StudentTCopula", (0.085, 12.993)),
            (4, 12, {8, 6}, "StudentTCopula", (0.118, 12.096)),
            (8, 18, {12, 6}, "StudentTCopula", (0.065, 17.316)),
            (12, 15, {18, 6}, "StudentTCopula", (0.231, 8.472)),
            (6, 13, {18, 15}, "StudentTCopula", (0.187, 8.708)),
            (17, 14, {11, 7}, "StudentTCopula", (0.183, 12.224)),
            (11, 15, {17, 7}, "StudentTCopula", (0.141, 13.679)),
            (7, 10, {11, 14}, "StudentTCopula", (0.278, 18.24)),
            (17, 13, {7, 15}, "GumbelCopula", (1.079, CopulaRotation.R180)),
            (7, 9, {13, 15}, "StudentTCopula", (0.107, 10.433)),
            (7, 18, {13, 15}, "StudentTCopula", (0.149, 14.702)),
        ],
        [
            (1, 8, {0, 12, 6}, "GaussianCopula", 0.069),
            (0, 18, {8, 12, 6}, "GaussianCopula", 0.057),
            (2, 6, {8, 4, 5}, "IndependentCopula", None),
            (3, 5, {8, 4, 6}, "GaussianCopula", 0.07),
            (3, 12, {8, 4, 6}, "ClaytonCopula", (0.069, CopulaRotation.R180)),
            (5, 16, {8, 19, 4}, "StudentTCopula", (0.066, 15.992)),
            (19, 6, {8, 4, 5}, "IndependentCopula", None),
            (4, 18, {8, 12, 6}, "StudentTCopula", (0.067, 11.861)),
            (8, 15, {18, 12, 6}, "StudentTCopula", (0.07, 10.413)),
            (12, 13, {18, 6, 15}, "StudentTCopula", (0.169, 12.941)),
            (6, 7, {18, 13, 15}, "StudentTCopula", (0.157, 13.95)),
            (14, 15, {17, 11, 7}, "StudentTCopula", (0.081, 18.335)),
            (17, 10, {11, 14, 7}, "StudentTCopula", (0.132, 24.724)),
            (11, 13, {17, 7, 15}, "GumbelCopula", (1.055, CopulaRotation.R180)),
            (17, 9, {7, 13, 15}, "StudentTCopula", (0.059, 13.694)),
            (17, 18, {7, 13, 15}, "StudentTCopula", (0.136, 16.533)),
        ],
        [
            (1, 18, {0, 8, 12, 6}, "IndependentCopula", None),
            (0, 4, {8, 18, 12, 6}, "IndependentCopula", None),
            (2, 3, {8, 4, 5, 6}, "StudentTCopula", (0.075, 18.971)),
            (2, 19, {8, 4, 5, 6}, "IndependentCopula", None),
            (5, 12, {8, 3, 4, 6}, "StudentTCopula", (0.049, 23.594)),
            (3, 18, {8, 4, 12, 6}, "StudentTCopula", (0.108, 13.488)),
            (16, 6, {8, 19, 4, 5}, "StudentTCopula", (-0.0434, 16.57)),
            (4, 15, {8, 18, 12, 6}, "StudentTCopula", (0.057, 11.517)),
            (8, 13, {18, 12, 6, 15}, "IndependentCopula", None),
            (12, 7, {18, 13, 6, 15}, "StudentTCopula", (0.138, 22.121)),
            (6, 17, {18, 15, 13, 7}, "StudentTCopula", (0.231, 20.335)),
            (15, 10, {17, 11, 14, 7}, "IndependentCopula", None),
            (14, 13, {17, 11, 15, 7}, "GaussianCopula", 0.043),
            (11, 9, {17, 15, 13, 7}, "GumbelCopula", (1.032, CopulaRotation.R180)),
            (9, 18, {17, 15, 13, 7}, "IndependentCopula", None),
        ],
        [
            (1, 4, {0, 6, 8, 12, 18}, "GaussianCopula", 0.074),
            (0, 3, {4, 6, 8, 12, 18}, "GaussianCopula", 0.137),
            (3, 19, {2, 4, 5, 6, 8}, "IndependentCopula", None),
            (2, 12, {3, 4, 5, 6, 8}, "IndependentCopula", None),
            (2, 16, {4, 5, 6, 8, 19}, "GaussianCopula", 0.097),
            (5, 18, {3, 4, 6, 8, 12}, "StudentTCopula", (0.053, 28.25)),
            (3, 15, {4, 6, 8, 12, 18}, "StudentTCopula", (-0.059, 24.602)),
            (4, 13, {6, 8, 12, 15, 18}, "StudentTCopula", (0.06, 23.614)),
            (8, 7, {6, 12, 13, 15, 18}, "StudentTCopula", (0.158, 16.712)),
            (12, 17, {6, 7, 13, 15, 18}, "GaussianCopula", 0.182),
            (6, 9, {7, 13, 15, 17, 18}, "GumbelCopula", (1.03, CopulaRotation.R0)),
            (10, 13, {7, 11, 14, 15, 17}, "IndependentCopula", None),
            (14, 9, {7, 11, 13, 15, 17}, "IndependentCopula", None),
            (11, 18, {7, 9, 13, 15, 17}, "IndependentCopula", None),
        ],
        [
            (1, 3, {0, 4, 6, 8, 12, 18}, "ClaytonCopula", (0.135, CopulaRotation.R0)),
            (0, 5, {3, 4, 6, 8, 12, 18}, "StudentTCopula", (0.093, 28.737)),
            (19, 12, {2, 3, 4, 5, 6, 8}, "IndependentCopula", None),
            (3, 16, {2, 4, 5, 6, 8, 19}, "GaussianCopula", 0.09),
            (2, 18, {3, 4, 5, 6, 8, 12}, "IndependentCopula", None),
            (5, 15, {3, 4, 6, 8, 12, 18}, "IndependentCopula", None),
            (3, 13, {4, 6, 8, 12, 15, 18}, "GaussianCopula", -0.057),
            (4, 7, {6, 8, 12, 13, 15, 18}, "GumbelCopula", (1.053, CopulaRotation.R0)),
            (8, 17, {6, 7, 12, 13, 15, 18}, "StudentTCopula", (0.217, 10.815)),
            (12, 9, {6, 7, 13, 15, 17, 18}, "IndependentCopula", None),
            (6, 11, {7, 9, 13, 15, 17, 18}, "IndependentCopula", None),
            (10, 9, {7, 11, 13, 14, 15, 17}, "IndependentCopula", None),
            (14, 18, {7, 9, 11, 13, 15, 17}, "IndependentCopula", None),
        ],
        [
            (1, 5, {0, 3, 4, 6, 8, 12, 18}, "IndependentCopula", None),
            (0, 15, {3, 4, 5, 6, 8, 12, 18}, "IndependentCopula", None),
            (12, 16, {2, 3, 4, 5, 6, 8, 19}, "IndependentCopula", None),
            (19, 18, {2, 3, 4, 5, 6, 8, 12}, "IndependentCopula", None),
            (2, 15, {3, 4, 5, 6, 8, 12, 18}, "GaussianCopula", -0.079),
            (5, 13, {3, 4, 6, 8, 12, 15, 18}, "StudentTCopula", (0.044, 31.282)),
            (3, 7, {4, 6, 8, 12, 13, 15, 18}, "IndependentCopula", None),
            (4, 17, {6, 7, 8, 12, 13, 15, 18}, "StudentTCopula", (0.052, 31.787)),
            (8, 9, {6, 7, 12, 13, 15, 17, 18}, "StudentTCopula", (0.153, 10.724)),
            (12, 11, {6, 7, 9, 13, 15, 17, 18}, "StudentTCopula", (0.093, 26.646)),
            (6, 14, {7, 9, 11, 13, 15, 17, 18}, "GaussianCopula", 0.087),
            (10, 18, {7, 9, 11, 13, 14, 15, 17}, "IndependentCopula", None),
        ],
        [
            (1, 15, {0, 3, 4, 5, 6, 8, 12, 18}, "GaussianCopula", -0.07),
            (0, 13, {3, 4, 5, 6, 8, 12, 15, 18}, "GaussianCopula", 0.096),
            (16, 18, {2, 3, 4, 5, 6, 8, 12, 19}, "GaussianCopula", -0.053),
            (19, 15, {2, 3, 4, 5, 6, 8, 12, 18}, "IndependentCopula", None),
            (
                2,
                13,
                {3, 4, 5, 6, 8, 12, 15, 18},
                "ClaytonCopula",
                (0.087, CopulaRotation.R90),
            ),
            (5, 7, {3, 4, 6, 8, 12, 13, 15, 18}, "IndependentCopula", None),
            (3, 17, {4, 6, 7, 8, 12, 13, 15, 18}, "IndependentCopula", None),
            (4, 9, {6, 7, 8, 12, 13, 15, 17, 18}, "StudentTCopula", (0.149, 24.452)),
            (8, 11, {6, 7, 9, 12, 13, 15, 17, 18}, "StudentTCopula", (0.099, 32.757)),
            (12, 14, {6, 7, 9, 11, 13, 15, 17, 18}, "StudentTCopula", (0.052, 22.87)),
            (6, 10, {7, 9, 11, 13, 14, 15, 17, 18}, "IndependentCopula", None),
        ],
        [
            (1, 13, {0, 3, 4, 5, 6, 8, 12, 15, 18}, "GaussianCopula", -0.069),
            (0, 2, {3, 4, 5, 6, 8, 12, 13, 15, 18}, "IndependentCopula", None),
            (
                16,
                15,
                {2, 3, 4, 5, 6, 8, 12, 18, 19},
                "StudentTCopula",
                (-0.055, 18.329),
            ),
            (
                19,
                13,
                {2, 3, 4, 5, 6, 8, 12, 15, 18},
                "GumbelCopula",
                (1.031, CopulaRotation.R180),
            ),
            (
                2,
                7,
                {3, 4, 5, 6, 8, 12, 13, 15, 18},
                "ClaytonCopula",
                (0.057, CopulaRotation.R270),
            ),
            (5, 17, {3, 4, 6, 7, 8, 12, 13, 15, 18}, "IndependentCopula", None),
            (3, 9, {4, 6, 7, 8, 12, 13, 15, 17, 18}, "GaussianCopula", -0.05),
            (
                4,
                11,
                {6, 7, 8, 9, 12, 13, 15, 17, 18},
                "StudentTCopula",
                (0.093, 25.269),
            ),
            (
                8,
                14,
                {6, 7, 9, 11, 12, 13, 15, 17, 18},
                "StudentTCopula",
                (0.082, 15.969),
            ),
            (
                12,
                10,
                {6, 7, 9, 11, 13, 14, 15, 17, 18},
                "StudentTCopula",
                (0.108, 31.967),
            ),
        ],
        [
            (
                1,
                2,
                {0, 3, 4, 5, 6, 8, 12, 13, 15, 18},
                "StudentTCopula",
                (0.084, 24.929),
            ),
            (0, 19, {2, 3, 4, 5, 6, 8, 12, 13, 15, 18}, "IndependentCopula", None),
            (16, 13, {2, 3, 4, 5, 6, 8, 12, 15, 18, 19}, "GaussianCopula", -0.071),
            (19, 7, {2, 3, 4, 5, 6, 8, 12, 13, 15, 18}, "IndependentCopula", None),
            (2, 17, {3, 4, 5, 6, 7, 8, 12, 13, 15, 18}, "IndependentCopula", None),
            (
                5,
                9,
                {3, 4, 6, 7, 8, 12, 13, 15, 17, 18},
                "StudentTCopula",
                (0.072, 29.067),
            ),
            (3, 11, {4, 6, 7, 8, 9, 12, 13, 15, 17, 18}, "IndependentCopula", None),
            (4, 14, {6, 7, 8, 9, 11, 12, 13, 15, 17, 18}, "IndependentCopula", None),
            (
                8,
                10,
                {6, 7, 9, 11, 12, 13, 14, 15, 17, 18},
                "StudentTCopula",
                (-0.047, 41.265),
            ),
        ],
        [
            (1, 19, {0, 2, 3, 4, 5, 6, 8, 12, 13, 15, 18}, "GaussianCopula", -0.062),
            (
                0,
                16,
                {2, 3, 4, 5, 6, 8, 12, 13, 15, 18, 19},
                "GumbelCopula",
                (1.029, CopulaRotation.R180),
            ),
            (16, 7, {2, 3, 4, 5, 6, 8, 12, 13, 15, 18, 19}, "GaussianCopula", -0.08),
            (19, 17, {2, 3, 4, 5, 6, 7, 8, 12, 13, 15, 18}, "IndependentCopula", None),
            (2, 9, {3, 4, 5, 6, 7, 8, 12, 13, 15, 17, 18}, "IndependentCopula", None),
            (5, 11, {3, 4, 6, 7, 8, 9, 12, 13, 15, 17, 18}, "IndependentCopula", None),
            (3, 14, {4, 6, 7, 8, 9, 11, 12, 13, 15, 17, 18}, "IndependentCopula", None),
            (
                4,
                10,
                {6, 7, 8, 9, 11, 12, 13, 14, 15, 17, 18},
                "IndependentCopula",
                None,
            ),
        ],
        [
            (1, 16, {0, 2, 3, 4, 5, 6, 8, 12, 13, 15, 18, 19}, "GaussianCopula", 0.073),
            (
                0,
                7,
                {2, 3, 4, 5, 6, 8, 12, 13, 15, 16, 18, 19},
                "IndependentCopula",
                None,
            ),
            (
                16,
                17,
                {2, 3, 4, 5, 6, 7, 8, 12, 13, 15, 18, 19},
                "StudentTCopula",
                (-0.044, 25.049),
            ),
            (
                19,
                9,
                {2, 3, 4, 5, 6, 7, 8, 12, 13, 15, 17, 18},
                "IndependentCopula",
                None,
            ),
            (
                2,
                11,
                {3, 4, 5, 6, 7, 8, 9, 12, 13, 15, 17, 18},
                "IndependentCopula",
                None,
            ),
            (
                5,
                14,
                {3, 4, 6, 7, 8, 9, 11, 12, 13, 15, 17, 18},
                "StudentTCopula",
                (0.054, 20.005),
            ),
            (
                3,
                10,
                {4, 6, 7, 8, 9, 11, 12, 13, 14, 15, 17, 18},
                "IndependentCopula",
                None,
            ),
        ],
        [
            (
                1,
                7,
                {0, 2, 3, 4, 5, 6, 8, 12, 13, 15, 16, 18, 19},
                "IndependentCopula",
                None,
            ),
            (
                0,
                17,
                {2, 3, 4, 5, 6, 7, 8, 12, 13, 15, 16, 18, 19},
                "GaussianCopula",
                0.065,
            ),
            (
                16,
                9,
                {2, 3, 4, 5, 6, 7, 8, 12, 13, 15, 17, 18, 19},
                "IndependentCopula",
                None,
            ),
            (
                19,
                11,
                {2, 3, 4, 5, 6, 7, 8, 9, 12, 13, 15, 17, 18},
                "IndependentCopula",
                None,
            ),
            (
                2,
                14,
                {3, 4, 5, 6, 7, 8, 9, 11, 12, 13, 15, 17, 18},
                "IndependentCopula",
                None,
            ),
            (
                5,
                10,
                {3, 4, 6, 7, 8, 9, 11, 12, 13, 14, 15, 17, 18},
                "IndependentCopula",
                None,
            ),
        ],
        [
            (
                1,
                17,
                {0, 2, 3, 4, 5, 6, 7, 8, 12, 13, 15, 16, 18, 19},
                "IndependentCopula",
                None,
            ),
            (
                0,
                9,
                {2, 3, 4, 5, 6, 7, 8, 12, 13, 15, 16, 17, 18, 19},
                "GumbelCopula",
                (1.033, CopulaRotation.R270),
            ),
            (
                16,
                11,
                {2, 3, 4, 5, 6, 7, 8, 9, 12, 13, 15, 17, 18, 19},
                "IndependentCopula",
                None,
            ),
            (
                19,
                14,
                {2, 3, 4, 5, 6, 7, 8, 9, 11, 12, 13, 15, 17, 18},
                "IndependentCopula",
                None,
            ),
            (
                2,
                10,
                {3, 4, 5, 6, 7, 8, 9, 11, 12, 13, 14, 15, 17, 18},
                "IndependentCopula",
                None,
            ),
        ],
        [
            (
                1,
                9,
                {0, 2, 3, 4, 5, 6, 7, 8, 12, 13, 15, 16, 17, 18, 19},
                "IndependentCopula",
                None,
            ),
            (
                0,
                11,
                {2, 3, 4, 5, 6, 7, 8, 9, 12, 13, 15, 16, 17, 18, 19},
                "IndependentCopula",
                None,
            ),
            (
                16,
                14,
                {2, 3, 4, 5, 6, 7, 8, 9, 11, 12, 13, 15, 17, 18, 19},
                "GaussianCopula",
                0.053,
            ),
            (
                19,
                10,
                {2, 3, 4, 5, 6, 7, 8, 9, 11, 12, 13, 14, 15, 17, 18},
                "IndependentCopula",
                None,
            ),
        ],
        [
            (
                1,
                11,
                {0, 2, 3, 4, 5, 6, 7, 8, 9, 12, 13, 15, 16, 17, 18, 19},
                "IndependentCopula",
                None,
            ),
            (
                0,
                14,
                {2, 3, 4, 5, 6, 7, 8, 9, 11, 12, 13, 15, 16, 17, 18, 19},
                "IndependentCopula",
                None,
            ),
            (
                16,
                10,
                {2, 3, 4, 5, 6, 7, 8, 9, 11, 12, 13, 14, 15, 17, 18, 19},
                "IndependentCopula",
                None,
            ),
        ],
        [
            (
                1,
                14,
                {0, 2, 3, 4, 5, 6, 7, 8, 9, 11, 12, 13, 15, 16, 17, 18, 19},
                "GaussianCopula",
                0.044,
            ),
            (
                0,
                10,
                {2, 3, 4, 5, 6, 7, 8, 9, 11, 12, 13, 14, 15, 16, 17, 18, 19},
                "IndependentCopula",
                None,
            ),
        ],
        [
            (
                1,
                10,
                {0, 2, 3, 4, 5, 6, 7, 8, 9, 11, 12, 13, 14, 15, 16, 17, 18, 19},
                "IndependentCopula",
                None,
            )
        ],
    ]


def _check_vine_output(model, expected_marginals, expected_trees):
    for i, marginal in enumerate(model.marginal_distributions_):
        assert type(marginal).__name__ == expected_marginals[i]["name"]
        for key, val in expected_marginals[i]["params"].items():
            assert np.isclose(getattr(marginal, key), val, atol=1e-3)

    for i, tree in enumerate(model.trees_):
        assert tree.level == i
        assert len(tree.nodes) == 20 - i
        assert len(tree.edges) == 20 - i - 1

    for i, tree in enumerate(model.trees_):
        for j, edge in enumerate(tree.edges):
            expected_edge = expected_trees[i][j]

            assert edge.cond_sets.conditioned == (expected_edge[0], expected_edge[1])
            assert edge.cond_sets.conditioning == expected_edge[2]
            assert type(edge.copula).__name__ == expected_edge[3]

            expected_param = expected_edge[4]
            if isinstance(edge.copula, StudentTCopula):
                assert np.isclose(edge.copula.rho_, expected_param[0], 1e-2)
                assert np.isclose(edge.copula.dof_, expected_param[1], 1e-2)
            elif isinstance(edge.copula, GaussianCopula):
                assert np.isclose(edge.copula.rho_, expected_param, 1e-2)
            elif isinstance(edge.copula, IndependentCopula):
                pass
            else:
                assert np.isclose(edge.copula.theta_, expected_param[0], 1e-2)
                assert edge.copula.rotation_ == expected_param[1]


def test_vine_copula(X, expected_marginals, expected_trees):
    model = VineCopula(n_jobs=-1, max_depth=None)
    model.fit(X)
    _check_vine_output(model, expected_marginals, expected_trees)

    # The shape and plotting checks only need a small batch of samples.
    n_samples = 100
    sample = model.sample(n_samples=n_samples)
    assert sample.shape == (n_samples, 20)
    with pytest.warns(UserWarning, match="cannot sample all conditioning assets first"):
        sample = model.sample(
            n_samples=n_samples,
            conditioning={
                0: -0.4,
                1: (None, -0.5),
                2: np.full(n_samples, -0.3),
            },
        )
        assert sample.shape == (n_samples, 20)

    _ = model.fitted_repr

    _ = model.plot_scatter_matrix(X, n_samples=n_samples)
    with pytest.warns(UserWarning, match="cannot sample all conditioning assets first"):
        _ = model.plot_scatter_matrix(
            n_samples=n_samples,
            conditioning={
                0: -0.4,
                1: (None, -0.5),
                2: np.full(n_samples, -0.3),
            },
        )
        _ = model.plot_marginal_distributions(
            X.iloc[:n_samples],
            n_samples=n_samples,
            conditioning={
                0: -0.4,
                1: (None, -0.5),
                2: np.full(n_samples, -0.3),
            },
        )
    model.display_vine()


def test_vine_copula_score_samples(X):
    model = VineCopula(n_jobs=-1, max_depth=100)
    model.fit(X)

    assert model.n_params == 280
    res = model.score_samples(X)
    assert res.shape == (2263,)
    score = model.score(X)
    aic = model.aic(X)
    bic = model.bic(X)

    np.testing.assert_almost_equal(score, 139658.03, 1)
    np.testing.assert_almost_equal(aic, -278756.07, 1)
    np.testing.assert_almost_equal(bic, -277153.23, 1)


def test_log_transform(X):
    model = VineCopula(
        n_jobs=-1,
        max_depth=3,
        marginal_candidates=[Gaussian()],
        copula_candidates=[GaussianCopula()],
        central_assets=[0],
        log_transform=True,
        random_state=42,
    )
    model.fit(X)
    sample = model.sample(n_samples=1000, conditioning={0: np.full(1000, -0.8)})
    assert np.all(sample >= -1)
    model.set_params(log_transform=[True] * 20)
    model.fit(X)
    sample2 = model.sample(n_samples=1000, conditioning={0: np.full(1000, -0.8)})
    np.testing.assert_almost_equal(sample, sample2)
    model.set_params(log_transform={name: True for name in X.columns})
    model.fit(X)
    sample3 = model.sample(n_samples=1000, conditioning={0: np.full(1000, -0.8)})
    np.testing.assert_almost_equal(sample, sample3)


@pytest.mark.parametrize("max_depth", [2, 10, 100])
def test_clear_cache(X, max_depth):
    model = VineCopula(
        max_depth=max_depth,
        marginal_candidates=[Gaussian()],
        copula_candidates=[GaussianCopula()],
    )
    model.fit(X)
    for tree in model.trees_:
        for node in tree.nodes:
            if isinstance(node, RootNode):
                assert node.pseudo_values is None
            else:
                assert node._u is None
                assert node._v is None
    _ = model.sample(1000)
    for tree in model.trees_:
        for node in tree.nodes:
            if isinstance(node, RootNode):
                assert node.pseudo_values is None
            else:
                assert node._u is None
                assert node._v is None


def test_memory_fit(X):
    # Use enough rows for return arrays to dominate fixed Python overhead.
    X = np.tile(X, (4, 1))
    n_observations, n_assets = X.shape
    col = n_observations * 8

    def _model():
        return VineCopula(
            max_depth=100,
            marginal_candidates=[Gaussian()],
            copula_candidates=[GaussianCopula()],
        )

    _model().fit(X)
    gc.collect()

    already_tracing = tracemalloc.is_tracing()
    if not already_tracing:
        tracemalloc.start()
    try:
        tracemalloc.clear_traces()
        baseline = tracemalloc.get_traced_memory()[0]
        tracemalloc.reset_peak()
        _model().fit(X)
        current, peak = tracemalloc.get_traced_memory()
    finally:
        if not already_tracing:
            tracemalloc.stop()

    assert current - baseline < col * n_assets * 1.5
    expected_peak = col * 2 * (2 * n_assets - 1)
    assert peak - baseline < expected_peak * 1.5


def test_memory_sample(X):
    n_samples = 100_000
    n_assets = X.shape[1]
    col = n_samples * 8
    model = VineCopula(
        max_depth=None,
        marginal_candidates=[Gaussian()],
        copula_candidates=[GaussianCopula()],
    )
    model.fit(X)

    already_tracing = tracemalloc.is_tracing()
    if not already_tracing:
        tracemalloc.start()
    try:
        tracemalloc.clear_traces()
        baseline = tracemalloc.get_traced_memory()[0]
        tracemalloc.reset_peak()
        _ = model.sample(n_samples)
        current, peak = tracemalloc.get_traced_memory()
    finally:
        if not already_tracing:
            tracemalloc.stop()

    expected_current = col * n_assets
    expected_peak_without_optim = col * 2 * (n_assets * (n_assets + 1) / 2)

    assert current - baseline < expected_current * 1.5
    assert peak - baseline < expected_peak_without_optim * 0.5


@pytest.mark.parametrize(
    "max_depth,central_assets,expected_trees",
    [
        (
            3,
            ["AAPL"],
            [
                [
                    (0, 1, set(), "StudentTCopula", (0.465, 5.146)),
                    (0, 2, set(), "StudentTCopula", (0.373, 3.643)),
                    (0, 3, set(), "StudentTCopula", (0.39, 6.974)),
                    (0, 4, set(), "StudentTCopula", (0.295, 4.047)),
                    (0, 5, set(), "StudentTCopula", (0.326, 3.552)),
                    (0, 6, set(), "StudentTCopula", (0.435, 3.553)),
                    (0, 7, set(), "StudentTCopula", (0.306, 5.617)),
                    (0, 8, set(), "StudentTCopula", (0.413, 3.366)),
                    (0, 9, set(), "StudentTCopula", (0.307, 3.883)),
                    (0, 10, set(), "StudentTCopula", (0.286, 5.318)),
                    (0, 11, set(), "StudentTCopula", (0.267, 5.532)),
                    (0, 12, set(), "StudentTCopula", (0.658, 2.677)),
                    (0, 13, set(), "StudentTCopula", (0.369, 3.955)),
                    (0, 14, set(), "StudentTCopula", (0.313, 4.428)),
                    (0, 15, set(), "StudentTCopula", (0.311, 4.36)),
                    (0, 16, set(), "StudentTCopula", (0.184, 6.461)),
                    (0, 17, set(), "StudentTCopula", (0.369, 5.011)),
                    (0, 18, set(), "StudentTCopula", (0.304, 5.469)),
                    (0, 19, set(), "StudentTCopula", (0.3, 3.996)),
                ],
                [
                    (1, 12, {0}, "StudentTCopula", (0.273, 9.444)),
                    (2, 8, {0}, "StudentTCopula", (0.875, 3.406)),
                    (3, 6, {0}, "StudentTCopula", (0.464, 7.25)),
                    (4, 8, {0}, "StudentTCopula", (0.481, 5.682)),
                    (4, 19, {0}, "StudentTCopula", (0.837, 4.016)),
                    (5, 8, {0}, "StudentTCopula", (0.484, 5.18)),
                    (6, 8, {0}, "StudentTCopula", (0.343, 6.512)),
                    (6, 12, {0}, "StudentTCopula", (0.327, 10.994)),
                    (6, 18, {0}, "StudentTCopula", (0.373, 5.078)),
                    (7, 11, {0}, "StudentTCopula", (0.547, 5.173)),
                    (7, 15, {0}, "StudentTCopula", (0.461, 5.229)),
                    (7, 17, {0}, "StudentTCopula", (0.416, 5.324)),
                    (9, 13, {0}, "StudentTCopula", (0.711, 4.173)),
                    (10, 14, {0}, "StudentTCopula", (0.507, 5.076)),
                    (11, 14, {0}, "StudentTCopula", (0.56, 6.344)),
                    (13, 15, {0}, "StudentTCopula", (0.629, 4.543)),
                    (15, 18, {0}, "StudentTCopula", (0.415, 7.817)),
                    (16, 19, {0}, "StudentTCopula", (0.468, 6.769)),
                ],
                [
                    (1, 6, {0, 12}, "StudentTCopula", (0.092, 31.6)),
                    (2, 5, {8, 0}, "GaussianCopula", 0.114),
                    (3, 8, {0, 6}, "StudentTCopula", (0.222, 13.873)),
                    (3, 18, {0, 6}, "StudentTCopula", (0.112, 11.058)),
                    (8, 19, {0, 4}, "StudentTCopula", (0.178, 13.153)),
                    (4, 5, {8, 0}, "StudentTCopula", (0.262, 16.03)),
                    (4, 6, {8, 0}, "StudentTCopula", (0.084, 9.346)),
                    (4, 16, {0, 19}, "StudentTCopula", (0.151, 32.266)),
                    (8, 12, {0, 6}, "StudentTCopula", (0.171, 12.214)),
                    (6, 15, {0, 18}, "StudentTCopula", (0.204, 9.696)),
                    (11, 15, {0, 7}, "StudentTCopula", (0.157, 12.131)),
                    (11, 17, {0, 7}, "StudentTCopula", (0.189, 8.638)),
                    (7, 14, {0, 11}, "StudentTCopula", (0.296, 9.464)),
                    (7, 13, {0, 15}, "StudentTCopula", (0.244, 9.197)),
                    (9, 15, {0, 13}, "StudentTCopula", (0.279, 7.945)),
                    (10, 11, {0, 14}, "StudentTCopula", (0.34, 10.991)),
                    (13, 18, {0, 15}, "StudentTCopula", (0.201, 14.0)),
                ],
            ],
        ),
        (
            4,
            [1, 2],
            [
                [
                    (0, 1, set(), "StudentTCopula", (0.465, 5.146)),
                    (1, 2, set(), "GumbelCopula", (1.255, CopulaRotation.R180)),
                    (1, 12, set(), "GumbelCopula", (1.471, CopulaRotation.R180)),
                    (2, 3, set(), "StudentTCopula", (0.417, 5.034)),
                    (2, 4, set(), "StudentTCopula", (0.519, 4.77)),
                    (2, 5, set(), "StudentTCopula", (0.538, 4.129)),
                    (2, 6, set(), "StudentTCopula", (0.409, 4.362)),
                    (2, 7, set(), "StudentTCopula", (0.293, 4.18)),
                    (2, 8, set(), "StudentTCopula", (0.898, 3.068)),
                    (2, 9, set(), "StudentTCopula", (0.304, 3.423)),
                    (2, 10, set(), "StudentTCopula", (0.241, 4.888)),
                    (2, 11, set(), "StudentTCopula", (0.294, 5.032)),
                    (2, 13, set(), "StudentTCopula", (0.224, 3.986)),
                    (2, 14, set(), "StudentTCopula", (0.326, 3.82)),
                    (2, 15, set(), "StudentTCopula", (0.23, 3.408)),
                    (2, 16, set(), "StudentTCopula", (0.332, 7.526)),
                    (2, 17, set(), "StudentTCopula", (0.401, 4.074)),
                    (2, 18, set(), "StudentTCopula", (0.244, 4.603)),
                    (2, 19, set(), "StudentTCopula", (0.52, 4.318)),
                ],
                [
                    (0, 2, {1}, "StudentTCopula", (0.29, 6.836)),
                    (2, 12, {1}, "StudentTCopula", (0.313, 5.706)),
                    (1, 3, {2}, "StudentTCopula", (0.222, 12.157)),
                    (1, 4, {2}, "StudentTCopula", (0.121, 17.497)),
                    (1, 5, {2}, "StudentTCopula", (0.093, 16.457)),
                    (1, 6, {2}, "StudentTCopula", (0.234, 13.394)),
                    (1, 7, {2}, "GumbelCopula", (1.058, CopulaRotation.R180)),
                    (1, 8, {2}, "StudentTCopula", (0.049, 16.987)),
                    (1, 9, {2}, "StudentTCopula", (0.069, 20.653)),
                    (1, 10, {2}, "StudentTCopula", (0.118, 15.685)),
                    (1, 11, {2}, "GaussianCopula", 0.069),
                    (1, 13, {2}, "StudentTCopula", (0.108, 18.501)),
                    (1, 14, {2}, "StudentTCopula", (0.126, 17.163)),
                    (1, 15, {2}, "StudentTCopula", (0.096, 17.402)),
                    (1, 16, {2}, "GaussianCopula", 0.103),
                    (1, 17, {2}, "GaussianCopula", 0.141),
                    (1, 18, {2}, "StudentTCopula", (0.129, 22.125)),
                    (1, 19, {2}, "StudentTCopula", (0.064, 25.891)),
                ],
                [
                    (0, 12, {1, 2}, "StudentTCopula", (0.539, 5.335)),
                    (12, 13, {1, 2}, "StudentTCopula", (0.383, 7.558)),
                    (3, 6, {1, 2}, "StudentTCopula", (0.43, 7.936)),
                    (4, 9, {1, 2}, "StudentTCopula", (0.23, 6.625)),
                    (4, 19, {1, 2}, "StudentTCopula", (0.792, 3.526)),
                    (5, 19, {1, 2}, "StudentTCopula", (0.317, 6.716)),
                    (6, 8, {1, 2}, "StudentTCopula", (0.236, 13.919)),
                    (6, 18, {1, 2}, "StudentTCopula", (0.395, 5.773)),
                    (7, 11, {1, 2}, "StudentTCopula", (0.536, 5.206)),
                    (7, 13, {1, 2}, "StudentTCopula", (0.482, 6.539)),
                    (7, 17, {1, 2}, "StudentTCopula", (0.413, 5.754)),
                    (9, 13, {1, 2}, "StudentTCopula", (0.724, 4.296)),
                    (10, 14, {1, 2}, "StudentTCopula", (0.51, 5.123)),
                    (11, 14, {1, 2}, "StudentTCopula", (0.545, 6.659)),
                    (13, 15, {1, 2}, "StudentTCopula", (0.647, 4.997)),
                    (15, 18, {1, 2}, "StudentTCopula", (0.435, 7.798)),
                    (16, 19, {1, 2}, "StudentTCopula", (0.405, 8.888)),
                ],
                [
                    (0, 13, {1, 2, 12}, "StudentTCopula", (0.17, 18.522)),
                    (12, 7, {1, 2, 13}, "StudentTCopula", (0.166, 18.186)),
                    (3, 18, {1, 2, 6}, "StudentTCopula", (0.113, 11.777)),
                    (9, 19, {1, 2, 4}, "StudentTCopula", (0.079, 12.271)),
                    (4, 13, {9, 2, 1}, "IndependentCopula", None),
                    (4, 5, {1, 2, 19}, "StudentTCopula", (0.072, 34.646)),
                    (4, 16, {1, 2, 19}, "StudentTCopula", (0.132, 31.219)),
                    (8, 18, {1, 2, 6}, "ClaytonCopula", (0.092, CopulaRotation.R0)),
                    (6, 15, {1, 18, 2}, "StudentTCopula", (0.229, 13.278)),
                    (11, 13, {1, 2, 7}, "StudentTCopula", (0.175, 15.813)),
                    (11, 17, {1, 2, 7}, "StudentTCopula", (0.174, 9.347)),
                    (7, 14, {1, 2, 11}, "StudentTCopula", (0.303, 10.202)),
                    (7, 15, {1, 2, 13}, "StudentTCopula", (0.257, 9.96)),
                    (9, 15, {1, 2, 13}, "StudentTCopula", (0.27, 8.787)),
                    (10, 11, {1, 2, 14}, "StudentTCopula", (0.343, 11.826)),
                    (13, 18, {1, 2, 15}, "StudentTCopula", (0.228, 14.144)),
                ],
            ],
        ),
    ],
)
def test_vine_copula_truncated_central_assets_output(
    X, expected_marginals, max_depth, central_assets, expected_trees
):
    model = VineCopula(n_jobs=-1, max_depth=max_depth, central_assets=central_assets)
    model.fit(X)
    _check_vine_output(model, expected_marginals, expected_trees)
    _ = model.sample(n_samples=4)


def test_vine_copula_conditional_sampling(X):
    model = VineCopula(
        n_jobs=-1, max_depth=3, central_assets=["AMD", "BAC"], random_state=42
    )
    model.fit(X)
    sample1 = model.sample(
        n_samples=4,
        conditioning={
            1: [-0.1, -0.2, -0.3, -0.4],
            2: [-0.2, -0.3, -0.4, -0.5],
        },
    )
    sample2 = model.sample(
        n_samples=4,
        conditioning={
            "AMD": [-0.1, -0.2, -0.3, -0.4],
            "BAC": [-0.2, -0.3, -0.4, -0.5],
        },
    )
    np.testing.assert_array_almost_equal(sample1, sample2)
    np.testing.assert_array_almost_equal(
        sample1,
        [
            [
                -0.1703,
                -0.1,
                -0.2,
                -0.21003,
                -0.08114,
                -0.15039,
                -0.18029,
                0.00229,
                -0.27457,
                -0.0378,
                -0.00639,
                -0.00263,
                -0.11932,
                -0.03277,
                -0.00887,
                -0.08104,
                -0.119,
                0.05647,
                -0.06866,
                -0.10083,
            ],
            [
                0.05608,
                -0.2,
                -0.3,
                -0.02325,
                -0.00478,
                -0.2385,
                0.03557,
                -0.03264,
                -0.31483,
                0.12065,
                -0.31705,
                -0.10589,
                -0.07256,
                0.10168,
                -0.18033,
                -0.01661,
                -0.04237,
                0.01604,
                -0.01998,
                -0.09919,
            ],
            [
                -0.13601,
                -0.3,
                -0.4,
                -0.22985,
                -0.25129,
                -0.10667,
                0.03695,
                -0.10126,
                -0.53794,
                -0.26629,
                0.09766,
                -0.12353,
                -0.25736,
                0.00743,
                -0.09074,
                -0.16705,
                -0.17703,
                -0.11563,
                -0.10449,
                -0.20143,
            ],
            [
                -0.15949,
                -0.4,
                -0.5,
                -0.01675,
                -0.1219,
                -0.32686,
                -0.04196,
                -0.15429,
                -0.52337,
                0.14391,
                -0.05312,
                -0.14434,
                -0.09832,
                -0.0272,
                -0.19337,
                0.0621,
                -0.09567,
                0.00507,
                -0.07022,
                -0.14229,
            ],
        ],
        5,
    )


@pytest.mark.filterwarnings("error::UserWarning")
def test_vine_conditional_sample_without_central_assets(X):
    model = VineCopula(
        marginal_candidates=[Gaussian()],
        copula_candidates=[GaussianCopula()],
        random_state=42,
    )
    model.fit(X)

    values = np.array([-0.05, 0.0, 0.05])
    for i in range(X.shape[1]):
        samples = model.sample(n_samples=len(values), conditioning={i: values})
        assert samples.shape == (len(values), X.shape[1])
        np.testing.assert_array_equal(samples[:, i], values)

    # BAC and JPM are positively correlated. Reusing the seed isolates the effect of the
    # BAC return on each simulated JPM return.
    jpm = X.columns.get_loc("JPM")
    down = model.sample(n_samples=5, conditioning={"BAC": -0.05})
    up = model.sample(n_samples=5, conditioning={"BAC": 0.05})
    assert np.all(down[:, jpm] < up[:, jpm])

    # BAC and JPM share an edge in the first tree, so both can be sampled first without
    # being marked as central during fitting.
    samples = model.sample(conditioning={"BAC": -0.05, "JPM": -0.04})
    np.testing.assert_array_equal(
        samples[0, X.columns.get_indexer(["BAC", "JPM"])], [-0.05, -0.04]
    )


@pytest.fixture(scope="module")
def gaussian_vine(X):
    model = VineCopula(
        marginal_candidates=[Gaussian()],
        copula_candidates=[GaussianCopula()],
        central_assets=["AAPL", "JPM", "XOM"],
        n_jobs=1,
        random_state=42,
    )
    return model.fit(X)


@pytest.fixture(scope="module")
def gaussian_vine_moments(gaussian_vine):
    """Estimate the unconditional moments once for all conditioning sets.

    Parameters
    ----------
    gaussian_vine : VineCopula
        Fitted vine with Gaussian marginals and copulas.

    Returns
    -------
    mean : ndarray of shape (n_assets,)
        Sample mean of each asset.

    cov : ndarray of shape (n_assets, n_assets)
        Sample covariance matrix.
    """
    samples = gaussian_vine.sample(n_samples=100_000)
    return samples.mean(axis=0), np.cov(samples.T)


@pytest.mark.parametrize(
    "assets", [["BAC"], ["GE"], ["JPM"], ["AAPL", "JPM"], ["AAPL", "JPM", "XOM"]]
)
@pytest.mark.filterwarnings("error::UserWarning")
def test_vine_conditional_sample_distribution(
    X, gaussian_vine, gaussian_vine_moments, assets
):
    """With Gaussian marginals and copulas, the conditional law has a closed form."""
    mean, cov = gaussian_vine_moments
    std = np.sqrt(np.diag(cov))

    cond = [X.columns.get_loc(asset) for asset in assets]
    free = [i for i in range(X.shape[1]) if i not in cond]
    values = mean[cond] - 2 * std[cond]
    beta = np.linalg.solve(cov[np.ix_(cond, cond)], cov[np.ix_(cond, free)]).T
    expected_mean = mean[free] + beta @ (values - mean[cond])
    expected_cov = cov[np.ix_(free, free)] - beta @ cov[np.ix_(cond, free)]

    samples = gaussian_vine.sample(
        n_samples=100_000,
        conditioning={asset: float(x) for asset, x in zip(assets, values, strict=True)},
    )[:, free]
    np.testing.assert_allclose(
        (samples.mean(axis=0) - expected_mean) / std[free], 0, atol=0.05
    )
    np.testing.assert_allclose(
        (np.cov(samples.T) - expected_cov) / np.outer(std[free], std[free]),
        0,
        atol=0.05,
    )


def test_vine_conditional_sample_incompatible_structure(gaussian_vine):
    """JPM links AAPL and XOM, so it cannot be sampled last given only these two."""
    with pytest.warns(
        UserWarning, match="may not follow the requested conditional"
    ) as record:
        samples = gaussian_vine.sample(conditioning={"XOM": -0.05, "AAPL": -0.05})
    assert len(record) == 1
    assert "central_assets=['AAPL', 'XOM']" in str(record[0].message)
    assert samples.shape == (1, 20)


def test_vine_conditional_sample_incompatible_indices(small_model):
    with pytest.warns(UserWarning, match=r"central_assets=\[1, 2\]"):
        small_model.sample(conditioning={2: -0.01, 1: -0.01})


@pytest.mark.parametrize("max_depth", [2, 3, 4, 10, None])
def test_vine_sampling_order_starts_with_conditioning_vars(X, max_depth):
    """Any single asset, and the set of central assets, can be sampled first."""
    central_assets = {0, 5, 9}
    model = VineCopula(
        max_depth=max_depth,
        marginal_candidates=[Gaussian()],
        copula_candidates=[GaussianCopula()],
        central_assets=list(central_assets),
        n_jobs=1,
    )
    model.fit(X.iloc[-300:])
    for conditioning_vars in [central_assets, *({i} for i in range(20))]:
        sampling_order = model._sampling_order(conditioning_vars=conditioning_vars)
        first_nodes = [node for node, _ in sampling_order[: len(conditioning_vars)]]
        assert {node.ref for node in first_nodes} == conditioning_vars


@pytest.mark.parametrize("max_depth", [*list(range(2, 22)), None])
def test_vine_truncated_sampling_order(X, max_depth):
    X = X.iloc[-300:]
    model = VineCopula(
        max_depth=max_depth,
        marginal_candidates=[Gaussian()],
        copula_candidates=[GaussianCopula()],
        n_jobs=1,
        random_state=42,
    )
    model.fit(X)
    samples = model.sample(n_samples=4)
    assert samples.shape == (4, 20)

    sampling_order = model._sampling_order()

    lvars = []
    for node, is_left in sampling_order[::-1]:
        i = 0 if is_left else 1
        if isinstance(node.ref, int):
            for var in lvars:
                assert var != node.ref
            lvars.append(node.ref)
        else:
            for var in lvars:
                assert var not in node.ref.cond_sets.conditioned
            lvars.append(node.ref.cond_sets.conditioned[i])


@pytest.mark.parametrize(
    "max_depth,expected",
    [
        (
            None,
            [
                [
                    0.01435,
                    0.00337,
                    -0.0102,
                    -0.00509,
                    -0.02818,
                    -0.0059,
                    0.0048,
                    -0.00724,
                    -0.00317,
                    -0.00315,
                    -0.01079,
                    -0.00762,
                    -0.00684,
                    0.00198,
                    -0.00401,
                    -0.00209,
                    -0.07279,
                    -0.00951,
                    -0.0119,
                    -0.01891,
                ],
                [
                    0.01138,
                    0.01645,
                    0.02791,
                    0.01334,
                    0.0482,
                    0.00432,
                    0.01399,
                    0.00253,
                    0.02548,
                    0.00626,
                    -0.0062,
                    0.01376,
                    0.00063,
                    0.00446,
                    0.00059,
                    0.01134,
                    0.09235,
                    0.01092,
                    0.01558,
                    0.0116,
                ],
            ],
        ),
        (
            4,
            [
                [
                    -0.00592,
                    -0.00204,
                    -0.00425,
                    -0.0002,
                    -0.01074,
                    -0.00886,
                    0.00482,
                    0.00238,
                    -0.00067,
                    -0.00869,
                    -0.0123,
                    -0.00069,
                    -0.01586,
                    -0.01794,
                    -0.00216,
                    -0.0057,
                    0.03551,
                    -0.00864,
                    -0.00223,
                    -0.0139,
                ],
                [
                    -0.0026,
                    0.00844,
                    0.00806,
                    0.00807,
                    0.00252,
                    0.00426,
                    0.0139,
                    0.00089,
                    0.01727,
                    0.00334,
                    0.01387,
                    -0.00483,
                    0.02242,
                    0.02012,
                    0.00378,
                    0.00027,
                    0.02284,
                    0.00453,
                    0.01901,
                    0.00358,
                ],
            ],
        ),
    ],
)
def test_vine_sample(X, max_depth, expected):
    model = VineCopula(max_depth=max_depth, n_jobs=-1, random_state=42)
    model.fit(X)
    sample = model.sample(
        n_samples=2,
    )
    np.testing.assert_array_almost_equal(sample, expected, 5)


def test_vine_sample_asymmetric_edge_margins():
    X = np.random.default_rng(0).uniform(size=(100, 4))
    model = VineCopula(
        fit_marginals=False,
        copula_candidates=[GaussianCopula()],
        central_assets=[0],
        random_state=42,
    ).fit(X)
    independence = IndependentCopula().fit(X[:, :2])
    edges = [edge for tree in model.trees_ for edge in tree.edges]
    for edge in edges:
        edge.copula = independence
    independent = model.sample(n_samples=16)
    rotated = ClaytonCopula().fit(X[:, :2])
    rotated.theta_ = 2.0
    rotated.rotation_ = CopulaRotation.R90

    # With only one dependent edge, its forward conditional CDF must recover
    # the independent draws for the simulated margin at every tree level.
    for edge in edges:
        edge.copula = rotated
        i, j = edge.cond_sets.conditioned
        draws = model.sample(n_samples=16)
        first_margin = np.allclose(draws[:, i], independent[:, i])
        draws[:, j if first_margin else i] = rotated.partial_derivative(
            draws[:, [i, j]], first_margin=first_margin
        )
        np.testing.assert_allclose(draws, independent)
        edge.copula = independence


def test_vine_sample_truncated_consistency(X):
    ref_model = VineCopula(max_depth=10, random_state=42)
    ref_model.fit(np.array(X)[:, :5])
    dummy_X = np.ones((len(X), 2)) / 2
    for i in [1, 2]:
        for edge in ref_model.trees_[-i].edges:
            edge.copula = IndependentCopula().fit(dummy_X)
    ref_samples = ref_model.sample(n_samples=4)

    model = VineCopula(max_depth=2, random_state=42)
    model.fit(np.array(X)[:, :5])
    samples = model.sample(n_samples=4)
    np.testing.assert_almost_equal(samples, ref_samples)


@pytest.mark.parametrize(
    "conditioning,log_transform,expected",
    [
        (
            {
                "BAC": -0.5,
                "UNH": (-0.6, -0.3),
                "WMT": (None, 0.4),
                "XOM": (-np.inf, 0),
                "AMD": (-0.4, None),
                "AAPL": (0.3, np.inf),
                "JPM": [-0.4, 0.5, -0.8],
            },
            False,
            [
                [
                    0.3,
                    0.02234,
                    -0.5,
                    -0.03185,
                    -0.03928,
                    -0.08719,
                    -0.01864,
                    -0.02632,
                    -0.4,
                    -0.02929,
                    -0.03127,
                    -0.03132,
                    0.04028,
                    -0.02775,
                    -0.05435,
                    0.00369,
                    -0.04681,
                    -0.3,
                    0.00378,
                    -0.03305,
                ],
                [
                    0.3,
                    -0.07427,
                    -0.5,
                    0.03896,
                    -0.01173,
                    0.02667,
                    0.02529,
                    -0.00985,
                    0.5,
                    -0.00735,
                    -0.03089,
                    -0.00285,
                    0.07034,
                    -0.02311,
                    0.00664,
                    0.01011,
                    0.0153,
                    -0.3,
                    -0.01312,
                    -0.00292,
                ],
                [
                    0.3,
                    0.07202,
                    -0.5,
                    0.00277,
                    -0.04373,
                    -0.06204,
                    -0.02702,
                    -0.04364,
                    -0.8,
                    -0.02434,
                    -0.02965,
                    -0.04025,
                    0.04739,
                    -0.01433,
                    -0.04103,
                    -0.0026,
                    -0.00669,
                    -0.3,
                    -0.01312,
                    -0.00907,
                ],
            ],
        ),
        (
            {
                "BAC": -0.5,
                "UNH": (-0.6, -0.3),
                "WMT": (None, 0.4),
                "XOM": (-np.inf, 0),
                "AMD": (-0.4, None),
                "AAPL": (0.3, np.inf),
                "JPM": [-0.4, 0.5, -0.8],
            },
            True,
            [
                [
                    0.3,
                    0.02156,
                    -0.5,
                    -0.03207,
                    -0.0388,
                    -0.08191,
                    -0.02063,
                    -0.02419,
                    -0.4,
                    -0.02905,
                    -0.03072,
                    -0.03093,
                    0.03967,
                    -0.02747,
                    -0.05289,
                    0.00362,
                    -0.04595,
                    -0.3,
                    0.0037,
                    -0.03262,
                ],
                [
                    0.3,
                    -0.0711,
                    -0.5,
                    0.03481,
                    -0.01205,
                    0.02403,
                    0.02179,
                    -0.01036,
                    0.5,
                    -0.0074,
                    -0.03039,
                    -0.00291,
                    0.06784,
                    -0.02297,
                    0.00654,
                    0.01005,
                    0.00783,
                    -0.3,
                    -0.01312,
                    -0.00293,
                ],
                [
                    0.3,
                    0.07276,
                    -0.5,
                    0.00274,
                    -0.04318,
                    -0.06015,
                    -0.02807,
                    -0.03936,
                    -0.8,
                    -0.02419,
                    -0.02914,
                    -0.03953,
                    0.04721,
                    -0.01426,
                    -0.0402,
                    -0.00262,
                    -0.00778,
                    -0.3,
                    -0.01312,
                    -0.00908,
                ],
            ],
        ),
    ],
)
def test_vine_conditional_sample(X, conditioning, log_transform, expected):
    model = VineCopula(
        marginal_candidates=[Gaussian()],
        copula_candidates=[GaussianCopula(), ClaytonCopula()],
        log_transform=log_transform,
        max_depth=5,
        central_assets=list(conditioning),
        random_state=42,
    )
    model.fit(X)
    sample = model.sample(n_samples=3, conditioning=conditioning)
    np.testing.assert_array_almost_equal(sample, expected, 5)


@pytest.mark.parametrize("dependence_method", list(DependenceMethod))
def test_vine_dependence_method(X, dependence_method):
    X = X.iloc[-300:, :6]
    model = VineCopula(
        marginal_candidates=[Gaussian()],
        copula_candidates=[GaussianCopula(), ClaytonCopula()],
        dependence_method=dependence_method,
        n_jobs=-1,
    )
    model.fit(X)


def test_vine_fit_raise():
    with pytest.raises(ValueError, match="The number of assets must be higher than 2"):
        X = np.array([[0.1, 0.2], [0.2, 0.25], [0.3, 0.35]])
        model = VineCopula(
            marginal_candidates=[Gaussian()],
            copula_candidates=[GaussianCopula()],
            n_jobs=-1,
        )
        model.fit(X)

    with pytest.raises(ValueError, match="`max_depth` must be higher than 1"):
        X = np.array([[0.1, 0.2, 0.5], [0.2, 0.25, 0.6], [0.3, 0.35, 0.7]])
        model = VineCopula(
            marginal_candidates=[Gaussian()],
            copula_candidates=[GaussianCopula()],
            n_jobs=-1,
            max_depth=1,
        )
        model.fit(X)

    with pytest.raises(ValueError, match="X must be in the interval"):
        X = np.array([[0.1, 0.2, 0.5], [0.2, 0.25, 0.6], [0.3, 0.35, 1.7]])
        model = VineCopula(
            marginal_candidates=[Gaussian()],
            copula_candidates=[GaussianCopula()],
            n_jobs=-1,
            fit_marginals=False,
        )
        model.fit(X)


def test_vine_sample_raise(X):
    model = VineCopula(
        marginal_candidates=[Gaussian()],
        copula_candidates=[GaussianCopula()],
    )
    model.fit(X)

    with pytest.raises(
        ValueError, match="`conditioning` must be provided for strictly"
    ):
        _ = model.sample(conditioning={name: [0.5] for name in X.columns})
    with pytest.raises(ValueError, match="When an array is provided"):
        _ = model.sample(conditioning={"AAPL": [[0.5], [0.5]]})


def test_vine_plot_raise(small_model):
    with pytest.raises(ValueError, match="X should be an 2D array"):
        small_model.plot_scatter_matrix(X=np.zeros((2, 2, 3)))
    with pytest.raises(ValueError, match="Found array with dim 3"):
        small_model.plot_marginal_distributions(X=np.zeros((2, 2, 3)))
    with pytest.raises(ValueError, match="expecting 3 features as input"):
        small_model.plot_marginal_distributions(X=np.zeros((2, 2)))


#
# def _test_fit_re_fit(X):
#     model = VineCopula(
#         max_depth=100,
#         marginal_candidates=[Gaussian()],
#         copula_candidates=[GaussianCopula()],
#         n_jobs=-1,
#         independence_level=1.5,
#         random_state=42
#     )
#     model.fit(X)
#     sample = model.sample(n_samples=int(5e5))
#     model.fit(sample)
#     sample = model.sample(n_samples=int(5e5))
#     model3 = sk.clone(model)
#     model3.fit(sample)
#     np.testing.assert_array_almost_equal(
#         model.sample(n_samples=5),
#         model3.sample(n_samples=5),
#     )

#
# def _generate_checks_marginals(model):
#     params = ["scale_", "loc_", "dof_", "a_", "b_"]
#     res = []
#     for dist in model.marginal_distributions_:
#         res.append(
#             {
#                 "name": type(dist).__name__,
#                 "params": {
#                     param: round(float(getattr(dist, param)), 5)
#                     for param in params
#                     if hasattr(dist, param)
#                 },
#             }
#         )
#     return res
#
#
# def _generate_checks(model):
#     trees = []
#     for tree in model.trees_:
#         edges = []
#         for edge in tree.edges:
#             if type(edge.copula).__name__ == "StudentTCopula":
#                 params = (
#                     round(float(edge.copula.rho_), 3),
#                     round(float(edge.copula.dof_), 3),
#                 )
#             elif type(edge.copula).__name__ == "GaussianCopula":
#                 params = round(float(edge.copula.rho_), 3)
#             elif type(edge.copula).__name__ == "IndependentCopula":
#                 params = None
#             else:
#                 params = round(float(edge.copula.theta_), 3), edge.copula.rotation_
#             edges.append(
#                 (
#                     edge.cond_sets.conditioned[0],
#                     edge.cond_sets.conditioned[1],
#                     edge.cond_sets.conditioning,
#                     type(edge.copula).__name__,
#                     params,
#                 )
#             )
#         trees.append(edges)
#     return trees


@pytest.fixture
def small_returns():
    rng = np.random.default_rng(0)
    return rng.standard_normal((100, 3)) * 0.01


@pytest.fixture
def small_uniforms():
    rng = np.random.default_rng(0)
    return rng.random((100, 3))


@pytest.fixture
def small_model(small_returns):
    model = VineCopula(
        marginal_candidates=[Gaussian()],
        copula_candidates=[GaussianCopula()],
        central_assets=[0],
        random_state=0,
    )
    return model.fit(small_returns)


@pytest.mark.parametrize("rotation", [CopulaRotation.R0, CopulaRotation.R180])
def test_vine_score_samples_when_similar_assets_diverge(rotation):
    """A day on which two similar assets diverge has a low but finite density."""
    copula = GumbelCopula(random_state=0)
    copula.theta_, copula.rotation_ = 12.0, rotation
    pair = norm.ppf(copula.sample(500))
    other = np.random.default_rng(0).standard_normal((500, 1))
    model = VineCopula(
        marginal_candidates=[Gaussian()],
        copula_candidates=[GumbelCopula()],
        random_state=0,
    )
    model.fit(0.01 * np.hstack([pair, other]))

    z = np.linspace(-3, 3, 13)
    X = np.array(np.meshgrid(z, z, [0.0])).reshape(3, -1).T
    scores = model.score_samples(0.01 * X)
    assert np.all(np.isfinite(scores))
    # The density along the diagonal exceeds the density of divergent moves.
    diverging = np.abs(X[:, 0] - X[:, 1]) > 1
    assert scores[X[:, 0] == X[:, 1]].min() > scores[diverging].max()


def test_vine_score_samples_log_transform(small_returns):
    model = VineCopula(
        marginal_candidates=[Gaussian()],
        copula_candidates=[GaussianCopula()],
        log_transform=True,
        random_state=0,
    )
    model.fit(small_returns)
    scores = model.score_samples(small_returns)
    assert scores.shape == (100,)
    assert np.all(np.isfinite(scores))


def test_vine_score_samples_log_transform_applies_jacobian(small_returns):
    """Scoring a log-transformed vine returns the density in return space.

    Fitting on ``log1p(X)`` maps the density, so the log-density of ``X``
    carries the change-of-variables term ``-sum(log1p(x))``.
    """
    params = dict(
        marginal_candidates=[Gaussian()],
        copula_candidates=[GaussianCopula()],
        random_state=0,
    )
    scores = (
        VineCopula(log_transform=True, **params)
        .fit(small_returns)
        .score_samples(small_returns)
    )
    log_returns = np.log1p(small_returns)
    untransformed = (
        VineCopula(log_transform=False, **params)
        .fit(log_returns)
        .score_samples(log_returns)
    )
    np.testing.assert_allclose(scores, untransformed - np.sum(log_returns, axis=1))


@pytest.mark.parametrize("mask", [[True, False, False], [1, 0, 0], [1.0, 0.0, 0.0]])
def test_vine_score_samples_log_transform_partial_mask(small_returns, mask):
    """Only the transformed columns contribute their Jacobian term."""
    params = dict(
        marginal_candidates=[Gaussian()],
        copula_candidates=[GaussianCopula()],
        random_state=0,
    )
    scores = (
        VineCopula(log_transform=mask, **params)
        .fit(small_returns)
        .score_samples(small_returns)
    )
    transformed = np.column_stack(
        [np.log1p(small_returns[:, 0]), small_returns[:, 1], small_returns[:, 2]]
    )
    untransformed = (
        VineCopula(log_transform=False, **params)
        .fit(transformed)
        .score_samples(transformed)
    )
    np.testing.assert_allclose(scores, untransformed - np.log1p(small_returns[:, 0]))


@pytest.mark.parametrize("log_transform", [True, [True, False, False]])
def test_vine_score_samples_log_transform_without_marginals(
    small_uniforms, log_transform
):
    """An independent copula contributes only the log-transform Jacobian."""
    X = np.where(log_transform, np.expm1(small_uniforms), small_uniforms)
    model = VineCopula(
        fit_marginals=False,
        log_transform=log_transform,
        copula_candidates=[IndependentCopula()],
        random_state=0,
    ).fit(X)

    expected = -np.sum(np.where(log_transform, small_uniforms, 0.0), axis=1)
    np.testing.assert_allclose(model.score_samples(X), expected)


def test_vine_score_samples_without_marginals(small_uniforms):
    model = VineCopula(
        fit_marginals=False, copula_candidates=[GaussianCopula()], random_state=0
    )
    model.fit(small_uniforms)
    scores = model.score_samples(small_uniforms)
    assert scores.shape == (100,)
    assert np.all(np.isfinite(scores))


def test_vine_sample_without_marginals_bounds_conditioning(small_uniforms):
    model = VineCopula(
        fit_marginals=False,
        copula_candidates=[GaussianCopula()],
        central_assets=[0],
        random_state=0,
    )
    model.fit(small_uniforms)
    sample = model.sample(n_samples=20, conditioning={0: (0.2, 0.8)})
    assert sample.shape == (20, 3)
    assert np.all((sample[:, 0] >= 0.2) & (sample[:, 0] <= 0.8))


def test_vine_conditioning_raise(small_model):
    with pytest.raises(ValueError, match="`conditioning` must be a dictionary"):
        small_model.sample(n_samples=5, conditioning=[0.5])
    with pytest.raises(ValueError, match="it must beof length 2"):
        small_model.sample(n_samples=5, conditioning={0: (0.1, 0.2, 0.3)})
    with pytest.raises(ValueError, match="lower bound must be lower than"):
        small_model.sample(n_samples=5, conditioning={0: (0.5, -0.5)})


@pytest.mark.parametrize(
    "bounds",
    [
        (1j, 0.8),
        (0.2, 1j),
        ("0.2", 0.8),
        (0.2, "0.8"),
        (False, 0.8),
        (0.2, True),
        (np.bool_(False), 0.8),
        (0.2, np.bool_(True)),
    ],
)
def test_vine_conditioning_rejects_invalid_bounds(small_model, bounds):
    """Conditioning bounds reject strings, complex numbers and booleans."""
    with pytest.raises(ValueError, match="bounds must be real numbers or None"):
        small_model.sample(n_samples=5, conditioning={0: bounds})


@pytest.mark.parametrize("value", ["abc", 1j, True, np.bool_(False)])
def test_vine_conditioning_rejects_invalid_scalar(small_model, value):
    """Scalar conditioning uses the same real-number check as bounds."""
    with pytest.raises(ValueError, match="Conditioning values should be numbers"):
        small_model.sample(n_samples=5, conditioning={0: value})


def test_vine_conditioning_keys_not_in_X(small_model):
    with pytest.raises(ValueError, match="99 is not in"):
        small_model.sample(n_samples=5, conditioning={99: 0.5})


def test_vine_sampling_order_incomplete(small_model):
    # A fitted state inconsistent with the trees is detected by the sanity check.
    small_model.n_features_in_ = 4
    with pytest.raises(ValueError, match="Sampling order computation failed"):
        small_model._sampling_order()


def test_vine_marginal_plot_invalid_feature_names(small_model, small_returns):
    X = pd.DataFrame(small_returns, columns=["A", "B", "C"])
    small_model.fit(X)

    with pytest.raises(ValueError, match="feature names should match"):
        small_model.plot_marginal_distributions(X[["B", "A", "C"]])
    with pytest.raises(ValueError, match="feature names should match"):
        small_model.plot_marginal_distributions(X.rename(columns={"A": "D"}))


@pytest.mark.parametrize("named", [False, True])
@pytest.mark.parametrize("with_history", [False, True])
@pytest.mark.parametrize("selector", ["positions", "names", "mixed", "all"])
def test_vine_marginal_plot_selectors(
    small_model, small_returns, named, with_history, selector
):
    asset_names = ["A", "B", "C"] if named else ["x0", "x1", "x2"]
    if named:
        small_returns = pd.DataFrame(small_returns, columns=asset_names)
        small_model.fit(small_returns)
    subsets = {
        "positions": [2, 0],
        "names": [asset_names[2], asset_names[0]],
        "mixed": [asset_names[2], 0],
        "all": None,
    }
    X = small_returns if with_history else None
    reference = small_model.plot_marginal_distributions(X=X, n_samples=100)
    figure = small_model.plot_marginal_distributions(
        X=X, subset=subsets[selector], n_samples=100
    )

    positions = range(3) if selector == "all" else [2, 0]
    stride = 2 if with_history else 1
    expected = [
        reference.data[stride * i + j] for i in positions for j in range(stride)
    ]
    assert [trace.name for trace in figure.data] == [trace.name for trace in expected]
    for trace, expected_trace in zip(figure.data, expected, strict=True):
        np.testing.assert_array_equal(trace.x, expected_trace.x)
        np.testing.assert_array_equal(trace.y, expected_trace.y)
    assert hasattr(small_model, "feature_names_in_") is named


@pytest.mark.parametrize(
    "subset,match",
    [
        (["missing"], "missing not found"),
        ([-1], "`subset` -1 is not in"),
        ([3], "`subset` 3 is not in"),
        ([1.5], "`subset` 1.5 is not in"),
        ([0, 0], "Duplicates found"),
    ],
)
def test_vine_marginal_plot_invalid_selectors(small_model, subset, match):
    with pytest.raises(ValueError, match=match):
        small_model.plot_marginal_distributions(subset=subset)
