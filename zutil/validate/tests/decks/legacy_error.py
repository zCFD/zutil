Ra = 1.0e5
Pr = 0.71

T_ref = 300.0
T_hot = 310.0
T_cold = 290.0

U_ref = 0.8087
Re = (Ra / Pr) ** 0.5

parameters = {
    "units": "SI",
    "reference": "IC_1",
    "restart": False,
    "time marching": {
        "unsteady": {
            "total time": 1.0,
            "time step": 1.0,
            "order": "second",
        },
        "cycles": 1000,
    },
    "equations": "incomp viscous",
    "incomp viscous": {
        "solve energy": "yes",
        "relax": 0.1,
        "order": "second",
    },
    "material": "air",
    "air": {
        "gamma": 1.4,
        "gas constant": 287.0,
        "Sutherlands const": 110.4,
        "Prandtl No": Pr,
        "Turbulent Prandtl No": 0.9,
        "gravity": [0.0, -9.81, 0.0],
        "thermal expansion coeff": 1.0 / T_ref,
    },
    "IC_1": {
        "temperature": T_ref,
        "pressure": 101325.0,
        "V": {
            "vector": [U_ref, 0.0, 0.0],
        },
        "Reynolds No": Re,
        "Reference Length": 1.0,
        "turbulence intensity": 0.01,
        "eddy viscosity ratio": 0.1,
    },
    "initial": "IC_4",
    "IC_4": {
        "temperature": T_ref,
        "pressure": 101325.0,
        "V": {
            "vector": [0.0, 0.0, 0.0],
        },
        "Reynolds No": Re,
        "turbulence intensity": 0.01,
        "eddy viscosity ratio": 0.1,
    },
    "BC_1": {
        "zone": [1],
        "type": "wall",
        "kind": "noslip",
        "temperature": {"scalar": T_hot},
    },
    "BC_2": {
        "zone": [2],
        "type": "wall",
        "kind": "noslip",
        "temperature": {"scalar": T_cold},
    },
    "BC_3": {
        "zone": [3, 4],
        "type": "wall",
        "kind": "noslip",
    },
    "BC_4": {
        "ref": 7,
        "type": "symmetry",
    },
    "write output": {
        "format": "vtk",
        "surface variables": ["V", "p", "T", "rho", "cp", "mu"],
        "volume variables": ["V", "p", "T", "rho", "mu"],
    },
    "report": {
        "frequency": 10,
    },
}
