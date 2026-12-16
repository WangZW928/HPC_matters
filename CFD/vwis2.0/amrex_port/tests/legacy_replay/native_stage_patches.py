"""Read-only trace calls inserted into staged legacy channel translation units.

The first advance has ti=0. Native restart-file writing skips that advance,
so the end-of-step pressure and flux are captured independently of WriteData.
"""

TRACE_PATCHES = {
    "FlowSolver.C": (
        (
            "    //Compute RHS_o\n",
            '    replay_write_stage("velocity-old", ti, d_data->getUcat());\n'
            '    replay_write_local_stage("velocity-local-old", ti, fda, d_data->getlUcat());\n'
            "    //Compute RHS_o\n",
        ),
        (
            "    d_rhs->CalculatePressureGradient();\n",
            "    d_rhs->CalculatePressureGradient();\n"
            '    replay_write_stage("rhs-old", ti, d_data->getRhs_o());\n'
            '    replay_write_stage("dp-old", ti, d_data->getDp());\n',
        ),
        (
            "    d_data->Contra2Cart();\n",
            "    d_data->Contra2Cart();\n"
            '    replay_write_stage("pressure", ti, d_data->getP());\n'
            '    replay_write_stage("flux-corrected", ti, Ucont);\n',
        ),
    ),
    "Integrator.C": (
        (
            "    SNESSolve(d_snes, PETSC_NULL, U);\n",
            "    SNESSolve(d_snes, PETSC_NULL, U);\n"
            '    replay_write_stage("predictor-snes", ti, U);\n',
        ),
        (
            "    d_bcs->FormBcs(ti, 1);\n",
            '    replay_write_stage("predictor-clipped", ti, Ucont);\n'
            "    d_bcs->FormBcs(ti, 1);\n",
        ),
    ),
    "PoissonSolver.C": (
        (
            "    PoissonRHS2_hypre(d_Vec_p_rhs, d_p_global_begin);\n",
            '    replay_write_stage("predictor-repaired", ti, d_data->getUcont());\n'
            "    PoissonRHS2_hypre(d_Vec_p_rhs, d_p_global_begin);\n",
        ),
        (
            "    SolvePoisson(ti);\n",
            "    SolvePoisson(ti);\n"
            '    replay_write_stage("phi", ti, d_Phi);\n',
        ),
    ),
}
